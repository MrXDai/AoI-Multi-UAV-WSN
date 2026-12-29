# src/solvers/ac_aotpaco.py
import numpy as np

from src.channel_aoi import ChannelAndAoIModel
from src.config import SimulationConfig
from src.solvers.aotpaco import AOTPACOSolver


class ACAOTPACOSolver(AOTPACOSolver):
    """
    AC-AOTPACO: Kế thừa AOTPACOSolver (giữ nguyên AHP init, tính AoI và FDR pruning)
    và bổ sung 4 cơ chế cải tiến lấy cảm hứng từ AC-ACO:
      1. Hệ số bay hơi pheromone thích nghi tuyến tính rho(t).
      2. Trọng số heuristic thích nghi theo hàm sigmoid b(t).
      3. Nhiễu hỗn loạn Logistic hai chiều theo từng cạnh, điều chỉnh cường độ
         gamma_c(t) dựa trên độ trì trệ của tập Pareto / nghiệm tốt nhất.
      4. Kẹp biên pheromone [tau_min, tau_max] để ổn định hội tụ.
    """

    def __init__(self, cfg: SimulationConfig, channel_model: ChannelAndAoIModel):
        super().__init__(cfg, channel_model)

    def _adaptive_rho(self, it: int, max_iter: int) -> float:
        """Giảm tuyến tính từ rho_max về rho_min theo tiến độ vòng lặp."""
        r_min = float(np.clip(self.cfg.ac_rho_min, 1e-4, 0.99))
        r_max = float(np.clip(self.cfg.ac_rho_max, r_min, 0.99))
        progress = it / max(max_iter - 1, 1)
        return float(r_max - progress * (r_max - r_min))

    def _adaptive_beta(self, it: int, max_iter: int) -> float:
        """
        Điều chỉnh trọng số heuristic b(t) theo hàm sigmoid mượt từ beta_start -> beta_end.
        Hỗ trợ cả 2 chiều: giảm dần (ưu tiên khai thác sớm) hoặc tăng dần (khám phá sớm).
        """
        b_start = float(self.cfg.ac_beta_start)
        b_end = float(self.cfg.ac_beta_end)
        k_sig = float(self.cfg.ac_beta_sigmoid_k)
        mid = float(self.cfg.ac_beta_sigmoid_mid)
        progress = it / max(max_iter - 1, 1)
        exponent = float(np.clip(-k_sig * (progress - mid), -60.0, 60.0))
        sig = 1.0 / (1.0 + np.exp(exponent))
        return float(b_start + (b_end - b_start) * sig)

    @staticmethod
    def _init_logistic_state(shape: tuple[int, int], rng: np.random.Generator) -> np.ndarray:
        """Khởi tạo trạng thái Logistic trong (0.05, 0.95), né các điểm suy biến 0.25, 0.5, 0.75."""
        z = rng.uniform(0.05, 0.95, size=shape)
        for bad in (0.25, 0.5, 0.75):
            mask = np.abs(z - bad) < 1e-3
            if np.any(mask):
                z[mask] = np.clip(z[mask] + 0.037, 0.05, 0.95)
        return z

    def _step_logistic_map(self, z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Cập nhật ánh xạ hỗn loạn Logistic: z <- r * z * (1 - z), với r trong (3.57, 4)."""
        r = float(np.clip(self.cfg.ac_logistic_r, 3.57, 3.9999))
        z_next = r * z * (1.0 - z)
        degenerate = (z_next <= 1e-6) | (z_next >= 1.0 - 1e-6)
        if np.any(degenerate):
            z_next[degenerate] = rng.uniform(0.05, 0.95, size=int(np.sum(degenerate)))
        return z_next

    def _chaos_intensity(self, stagnation_count: int) -> float:
        """Tăng dần cường độ nhiễu gamma_c(t) khi tập Pareto và nghiệm tốt nhất bị trì trệ."""
        c_min = float(max(0.0, self.cfg.ac_chaos_min))
        c_max = float(max(c_min, self.cfg.ac_chaos_max))
        patience = max(1, int(self.cfg.ac_stagnation_patience))
        if stagnation_count < patience:
            return c_min
        excess = min((stagnation_count - patience + 1) / patience, 1.0)
        return float(c_min + excess * (c_max - c_min))

    def optimize_cluster_trajectory(
        self,
        cluster_cp_indices: list,
        cp_coords_2d: np.ndarray,
        cp_to_sns: dict,
        zeta_sn_cp: np.ndarray,
        total_M: int,
        rng: np.random.Generator,
    ) -> dict:
        """Thực thi Algorithm 3 phiên bản AC-AOTPACO cho một cụm CP."""
        if not self.channel.cache_ready:
            self.channel.build_cache(cp_coords_2d, cp_to_sns, zeta_sn_cp)

        if len(cluster_cp_indices) == 0:
            return {
                "trips": [],
                "N_k": 0,
                "pareto_set": [],
                "convergence": [],
                "best_solution": None,
            }

        v0 = np.array(self.cfg.data_center_pos[:2], dtype=float)
        nodes_coords = np.vstack([v0, cp_coords_2d[cluster_cp_indices]])
        dist_mat = np.linalg.norm(
            nodes_coords[:, np.newaxis, :] - nodes_coords[np.newaxis, :, :],
            axis=-1,
        )

        # Trích xuất bảng tra cục bộ (index 0 là v_0, 1..L_k là các CP trong cụm)
        global_nodes = [0] + [cp_id + 1 for cp_id in cluster_cp_indices]
        local_flight_mat = self.channel.flight_time_mat[np.ix_(global_nodes, global_nodes)]
        local_upload = np.array(
            [0.0] + [self.channel.cp_upload_times[cid] for cid in cluster_cp_indices]
        )
        local_offload = np.array(
            [0.0] + [self.channel.cp_offload_times[cid] for cid in cluster_cp_indices]
        )
        local_sn_cnt = np.array(
            [0] + [self.channel.cp_sn_counts[cid] for cid in cluster_cp_indices]
        )
        local_int_aoi = np.array(
            [0.0] + [self.channel.cp_internal_aoi_sum[cid] for cid in cluster_cp_indices]
        )

        tau_min = float(max(1e-6, self.cfg.ac_tau_min))
        tau_max = float(max(tau_min, self.cfg.ac_tau_max))
        max_iter = max(1, int(self.cfg.aco_max_iter))
        num_ants = max(1, int(self.cfg.num_ants))

        # Bước 1: Khởi tạo pheromone bằng AHP rồi kẹp vào [tau_min, tau_max]
        tau = self.initialize_pheromone_ahp(cluster_cp_indices, cp_coords_2d, cp_to_sns)
        tau = np.clip(tau, tau_min, tau_max)
        z_chaos = self._init_logistic_state(tau.shape, rng)

        L_k = len(cluster_cp_indices)
        pareto_set = []
        convergence_history = []
        best_overall_sol = None
        stagnation_count = 0

        # Bước 2: Vòng lặp thế hệ AC-AOTPACO
        for it in range(max_iter):
            rho_t = self._adaptive_rho(it, max_iter)
            beta_t = self._adaptive_beta(it, max_iter)
            ant_solutions = []

            for _ in range(num_ants):
                unvisited_local = set(range(1, L_k + 1))
                trips_global = []
                edges_traversed = set()

                while unvisited_local:
                    curr_trip_local = []
                    curr_node = 0

                    acc_flight_from_v0 = 0.0
                    acc_inter_flights = 0.0
                    acc_upload = 0.0
                    acc_offload = 0.0
                    acc_weighted_aoi = 0.0
                    acc_sn_cnt = 0

                    while unvisited_local:
                        cand_arr = np.array(list(unvisited_local), dtype=int)
                        step_flights = local_flight_mat[curr_node, cand_arr]
                        return_flights = local_flight_mat[cand_arr, 0]
                        cand_uploads = local_upload[cand_arr]
                        cand_offloads = local_offload[cand_arr]
                        cand_cnts = local_sn_cnt[cand_arr]
                        cand_int_aois = local_int_aoi[cand_arr]

                        if curr_node == 0:
                            new_f0 = step_flights
                            new_inter = np.zeros_like(step_flights)
                        else:
                            new_f0 = np.full_like(step_flights, acc_flight_from_v0)
                            new_inter = acc_inter_flights + step_flights

                        new_up = acc_upload + cand_uploads
                        new_off = acc_offload + cand_offloads
                        trial_trip_times = new_f0 + new_inter + return_flights + new_up + new_off

                        # Kiểm tra ràng buộc C_1: t(c_k[n]) <= T_max
                        feasible_mask = trial_trip_times <= self.cfg.T_max
                        if not np.any(feasible_mask):
                            if len(curr_trip_local) == 0:
                                min_idx = int(np.argmin(trial_trip_times))
                                feasible_mask[min_idx] = True
                            else:
                                edges_traversed.add((curr_node, 0))
                                break

                        feas_cands = cand_arr[feasible_mask]
                        feas_trip_times = trial_trip_times[feasible_mask]
                        feas_step_flights = step_flights[feasible_mask]
                        feas_ret_flights = return_flights[feasible_mask]
                        feas_up = new_up[feasible_mask]
                        feas_off = new_off[feasible_mask]
                        feas_inter = new_inter[feasible_mask]
                        feas_cand_up = cand_uploads[feasible_mask]
                        feas_cand_cnt = cand_cnts[feasible_mask]
                        feas_cand_int_aoi = cand_int_aois[feasible_mask]

                        trial_peaks = feas_up + feas_inter + feas_ret_flights + feas_off
                        new_sn_cnts = np.maximum(acc_sn_cnt + feas_cand_cnt, 1)
                        step_for_wait = feas_step_flights if curr_node != 0 else 0.0
                        extra_wait = acc_sn_cnt * (step_for_wait + feas_cand_up) + feas_cand_int_aoi
                        trial_total_aois = (
                            acc_weighted_aoi
                            + extra_wait
                            + new_sn_cnts * (feas_ret_flights + feas_off)
                        )
                        trial_aves = trial_total_aois / new_sn_cnts

                        # Hàm heuristic và xác suất chuyển tiếp dùng beta_t thích nghi
                        rt_vals = self.cfg.T_max - feas_trip_times
                        d_ijs = np.maximum(dist_mat[curr_node, feas_cands], 1e-6)
                        phi_ijs = (
                            self.cfg.k_heuristic
                            * (rt_vals * np.exp(-(trial_aves + trial_peaks) / 1000.0))
                            / d_ijs
                        )

                        tau_vals = tau[curr_node, feas_cands]
                        weights = (tau_vals ** self.cfg.alpha_pheromone) * (
                            np.maximum(phi_ijs, 1e-12) ** beta_t
                        )
                        w_sum = float(np.sum(weights))
                        if not np.isfinite(w_sum) or w_sum <= 0.0:
                            probs = np.full(len(feas_cands), 1.0 / len(feas_cands), dtype=float)
                        else:
                            probs = weights / w_sum

                        chosen_pos = int(rng.choice(len(feas_cands), p=probs))
                        chosen_local = int(feas_cands[chosen_pos])

                        step_f = float(local_flight_mat[curr_node, chosen_local])
                        if curr_node == 0:
                            acc_flight_from_v0 = step_f
                        else:
                            acc_inter_flights += step_f
                            acc_weighted_aoi += acc_sn_cnt * step_f

                        c_up = float(local_upload[chosen_local])
                        c_off = float(local_offload[chosen_local])
                        c_cnt = int(local_sn_cnt[chosen_local])
                        c_int_aoi = float(local_int_aoi[chosen_local])

                        acc_weighted_aoi += acc_sn_cnt * c_up + c_int_aoi
                        acc_upload += c_up
                        acc_offload += c_off
                        acc_sn_cnt += c_cnt

                        edges_traversed.add((curr_node, chosen_local))
                        curr_trip_local.append(chosen_local)
                        unvisited_local.remove(chosen_local)
                        curr_node = chosen_local

                    edges_traversed.add((curr_node, 0))
                    trips_global.append([cluster_cp_indices[idx - 1] for idx in curr_trip_local])

                sol = self._compute_solution_metrics(trips_global, total_M)
                sol["edges"] = edges_traversed
                ant_solutions.append(sol)

            # Bước 3: Lọc nghiệm không bị trội và cập nhật tập Pareto (bỏ qua nghiệm trùng)
            iter_non_dominated = []
            for i, u_i in enumerate(ant_solutions):
                if not any(self._dominates(u_j, u_i) for j, u_j in enumerate(ant_solutions) if i != j):
                    iter_non_dominated.append(u_i)

            current_sol = iter_non_dominated[int(rng.integers(0, len(iter_non_dominated)))]

            pareto_improved = False
            for cand in iter_non_dominated:
                if any(self._dominates(existing, cand) for existing in pareto_set):
                    continue
                is_duplicate = any(
                    abs(existing["fit_ave"] - cand["fit_ave"]) <= 1e-12
                    and abs(existing["fit_peak"] - cand["fit_peak"]) <= 1e-12
                    for existing in pareto_set
                )
                if is_duplicate:
                    continue
                pareto_set = [
                    existing for existing in pareto_set if not self._dominates(cand, existing)
                ]
                pareto_set.append(cand)
                pareto_improved = True

            if len(pareto_set) > self.cfg.num_pos:
                pareto_set = self._prune_pareto_set_fdr(pareto_set)

            # Theo dõi độ trì trệ của tập Pareto và nghiệm tốt nhất toàn cục
            best_iter = min(ant_solutions, key=lambda x: x["ave_aoi"] + x["peak_aoi"])
            best_improved = False
            if best_overall_sol is None:
                best_overall_sol = best_iter
                best_improved = True
            else:
                curr_best_score = best_overall_sol["ave_aoi"] + best_overall_sol["peak_aoi"]
                cand_best_score = best_iter["ave_aoi"] + best_iter["peak_aoi"]
                if cand_best_score < curr_best_score - 1e-9:
                    best_overall_sol = best_iter
                    best_improved = True

            if best_improved or pareto_improved:
                stagnation_count = 0
            else:
                stagnation_count += 1

            # Bước 4: Cập nhật pheromone với rho(t), nhiễu hỗn loạn Logistic và kẹp biên
            delta_tau = np.zeros_like(tau)

            denom_local = max(
                self.cfg.mu_1 * (max(current_sol["ave_aoi"], 1e-9) ** self.cfg.omega_1)
                + self.cfg.mu_2 * (max(current_sol["peak_aoi"], 1e-9) ** self.cfg.omega_2),
                1e-12,
            )
            for (u_node, v_node) in current_sol["edges"]:
                delta_tau[u_node, v_node] += self.cfg.lambda_1 * (1.0 / denom_local)

            for p_sol in pareto_set:
                denom_p = max(
                    self.cfg.mu_1 * (max(p_sol["ave_aoi"], 1e-9) ** self.cfg.omega_1)
                    + self.cfg.mu_2 * (max(p_sol["peak_aoi"], 1e-9) ** self.cfg.omega_2),
                    1e-12,
                )
                for (u_node, v_node) in p_sol["edges"]:
                    delta_tau[u_node, v_node] += self.cfg.lambda_2 * (1.0 / denom_p)

            tau_base = (1.0 - rho_t) * tau + delta_tau
            z_chaos = self._step_logistic_map(z_chaos, rng)
            gamma_c = self._chaos_intensity(stagnation_count)
            chaos_factor = np.maximum(1.0 + gamma_c * (z_chaos - 0.5), 0.1)
            tau = np.clip(tau_base * chaos_factor, tau_min, tau_max)

            convergence_history.append({
                "iteration": it + 1,
                "best_path_value": best_overall_sol["path_planning_value"],
                "best_ave_aoi": best_overall_sol["ave_aoi"],
                "best_peak_aoi": best_overall_sol["peak_aoi"],
                "pareto_size": len(pareto_set),
            })

        return {
            "trips": best_overall_sol["trips"],
            "N_k": len(best_overall_sol["trips"]),
            "pareto_set": pareto_set,
            "convergence": convergence_history,
            "best_solution": best_overall_sol,
        }