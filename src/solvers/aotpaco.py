# aotpaco.py
import numpy as np
from src.config import SimulationConfig
from src.channel_aoi import ChannelAndAoIModel

class AOTPACOSolver:
    RI_TABLE = {
        1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
        6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
        11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59
    }

    def __init__(self, cfg: SimulationConfig, channel_model: ChannelAndAoIModel):
        self.cfg = cfg
        self.channel = channel_model

    def _ahp_weights_and_cr(self, matrix: np.ndarray) -> tuple:
        """Tính trọng số riêng AHP và tỷ số nhất quán CR theo Công thức (31)-(32)."""
        dim = matrix.shape[0]
        if dim <= 1:
            return np.ones(max(dim, 1), dtype=float), 0.0

        eigvals, eigvecs = np.linalg.eig(matrix)
        max_idx = int(np.argmax(np.real(eigvals)))
        lambda_max = float(np.real(eigvals[max_idx]))
        w = np.abs(np.real(eigvecs[:, max_idx]))
        w_sum = float(np.sum(w))
        w = w / w_sum if w_sum > 1e-12 else np.ones(dim, dtype=float) / max(dim, 1)

        ci = (lambda_max - dim) / max(dim - 1, 1) if dim > 1 else 0.0
        ri = self.RI_TABLE.get(dim, 1.59)
        cr = ci / ri if ri > 1e-12 else 0.0
        return w, cr

    def initialize_pheromone_ahp(self, cluster_cp_indices: list, cp_coords_2d: np.ndarray,
                                 cp_to_sns: dict) -> np.ndarray:
        """Khởi tạo ma trận Pheromone bằng AHP theo Công thức (28)-(33)."""
        v0 = np.array(self.cfg.data_center_pos[:2], dtype=float)
        nodes_coords = np.vstack([v0, cp_coords_2d[cluster_cp_indices]])
        num_nodes = len(nodes_coords)
        L_k = len(cluster_cp_indices)

        # Công thức (28): Ma trận C
        a_val = max(float(self.cfg.ahp_a), 1e-6)
        C_mat = np.array([[1.0, a_val],
                          [1.0 / a_val, 1.0]], dtype=float)
        w1, _ = self._ahp_weights_and_cr(C_mat)

        # Công thức (30): Ma trận B_2 theo lượng dữ liệu trung bình của CP
        ad_values = np.array([
            max(len(cp_to_sns.get(cp_id, [])) * self.cfg.w_m, 1.0)
            for cp_id in cluster_cp_indices
        ], dtype=float)
        B2 = ad_values[:, np.newaxis] / np.maximum(ad_values[np.newaxis, :], 1e-9)
        w3, _ = self._ahp_weights_and_cr(B2)

        tau = np.ones((num_nodes, num_nodes), dtype=float) * 1e-3
        for i in range(num_nodes):
            dists = np.linalg.norm(nodes_coords[1:] - nodes_coords[i], axis=1)
            dists = np.where(dists < 1e-3, 1.0, dists)

            # Công thức (29): Ma trận B_1
            B1 = dists[:, np.newaxis] / np.maximum(dists[np.newaxis, :], 1e-9)
            w2, _ = self._ahp_weights_and_cr(B1)

            # Công thức (33): Tổng hợp trọng số thành Pheromone khởi tạo
            for j_cp in range(L_k):
                if i != (j_cp + 1):
                    tau[i, j_cp + 1] = w1[0] * w2[j_cp] + w1[1] * w3[j_cp]
            tau[i, 0] = float(np.mean(tau[i, 1:])) if L_k > 0 else 1.0

        return np.clip(tau, 1e-4, None)

    def _compute_solution_metrics(self, trips_global_cp: list, total_M: int) -> dict:
        """
        Tính nhanh các chỉ số y(u), z(u), fit_ave, fit_peak, Ave-AoI, Peak-AoI
        theo Công thức (9)-(12) và (40)-(41) dựa trên bảng tra đã cache.
        """
        y_u = 0.0
        z_u = 0.0
        total_aoi_sum = 0.0
        total_sn_count = 0
        peak_aoi = 0.0
        total_path_cost = 0.0
        m_safe = max(float(total_M), 1.0)

        f_mat = self.channel.flight_time_mat
        up_arr = self.channel.cp_upload_times
        off_arr = self.channel.cp_offload_times
        cnt_arr = self.channel.cp_sn_counts
        int_aoi_arr = self.channel.cp_internal_aoi_sum

        for trip in trips_global_cp:
            if not trip:
                continue

            # Tính thời gian chuyến bay và AoI của chuyến bay trong O(|trip|)
            f_0_first = float(f_mat[0, trip[0] + 1])
            f_last_0 = float(f_mat[trip[-1] + 1, 0])

            inter_flights = 0.0
            upload_sum = 0.0
            offload_sum = 0.0
            weighted_aoi_sum = 0.0
            sn_before = 0
            M_l_prev = 0

            for idx, cp_id in enumerate(trip):
                phi_l = float(up_arr[cp_id])
                cnt_l = int(cnt_arr[cp_id])
                off_l = float(off_arr[cp_id])

                # Cộng dồn AoI: khi ở CP hiện tại, toàn bộ sn_before đã thu thập ở các CP trước phải chờ thêm phi_l
                weighted_aoi_sum += sn_before * phi_l + float(int_aoi_arr[cp_id])
                upload_sum += phi_l
                offload_sum += off_l

                z_u += (M_l_prev / m_safe) * phi_l
                M_l_curr = M_l_prev + cnt_l

                if idx < len(trip) - 1:
                    next_cp = trip[idx + 1]
                    f_step = float(f_mat[cp_id + 1, next_cp + 1])
                    inter_flights += f_step
                    # Toàn bộ M_l_curr cảm biến đã thu thập phải chờ thêm thời gian bay f_step
                    weighted_aoi_sum += M_l_curr * f_step
                    y_u += f_step
                    z_u += (M_l_curr / m_safe) * f_step

                sn_before = M_l_curr
                M_l_prev = M_l_curr

            trip_time = f_0_first + inter_flights + f_last_0 + upload_sum + offload_sum
            total_path_cost += trip_time

            # Cộng phần thời gian bay về v_0 (f_last_0) và thời gian offload cho tất cả cảm biến trong chuyến
            trip_aoi_total = weighted_aoi_sum + sn_before * (f_last_0 + offload_sum)
            total_aoi_sum += trip_aoi_total
            total_sn_count += sn_before

            # Theo Công thức (12): Cảm biến đầu tiên của CP đầu tiên trong chuyến luôn có AoI lớn nhất
            trip_peak = upload_sum + inter_flights + f_last_0 + offload_sum
            if trip_peak > peak_aoi:
                peak_aoi = trip_peak

        ave_aoi = total_aoi_sum / max(total_sn_count, 1) if total_sn_count > 0 else 1e6
        if total_sn_count == 0:
            peak_aoi = 1e6

        # Công thức (40) & (41)
        fit_ave = float(np.exp(-y_u / 1000.0))
        fit_peak = float(np.exp(-z_u / 1000.0))

        return {
            "trips": trips_global_cp,
            "y_u": y_u,
            "z_u": z_u,
            "fit_ave": fit_ave,
            "fit_peak": fit_peak,
            "ave_aoi": ave_aoi,
            "peak_aoi": peak_aoi,
            "path_planning_value": total_path_cost
        }

    @staticmethod
    def _dominates(u_i: dict, u_j: dict) -> bool:
        """Kiểm tra quan hệ trội Pareto u_i < u_j theo Công thức (42)."""
        cond1 = (u_i["fit_ave"] > u_j["fit_ave"]) and (u_i["fit_peak"] >= u_j["fit_peak"])
        cond2 = (u_i["fit_ave"] >= u_j["fit_ave"]) and (u_i["fit_peak"] > u_j["fit_peak"])
        return cond1 or cond2

    def _prune_pareto_set_fdr(self, pareto_set: list) -> list:
        """Cắt tỉa tập Pareto bằng chỉ số FDR theo Công thức (43)-(47)."""
        while len(pareto_set) > self.cfg.num_pos:
            avg_fit_ave = max(float(np.mean([u["fit_ave"] for u in pareto_set])), 1e-12)
            avg_fit_peak = max(float(np.mean([u["fit_peak"] for u in pareto_set])), 1e-12)

            fdr_values = []
            for u in pareto_set:
                fd_ave = 0.0 if u["fit_ave"] >= avg_fit_ave else (avg_fit_ave - u["fit_ave"])
                fd_peak = 0.0 if u["fit_peak"] >= avg_fit_peak else (avg_fit_peak - u["fit_peak"])
                fdr = np.sqrt((fd_ave / avg_fit_ave) ** 2 + (fd_peak / avg_fit_peak) ** 2)
                fdr_values.append(fdr)

            worst_idx = int(np.argmax(fdr_values))
            pareto_set.pop(worst_idx)

        return pareto_set

    def optimize_cluster_trajectory(self, cluster_cp_indices: list, cp_coords_2d: np.ndarray,
                                    cp_to_sns: dict, zeta_sn_cp: np.ndarray,
                                    total_M: int, rng: np.random.Generator) -> dict:
        """Thực thi Algorithm 3 (AOTPACO) tối ưu lộ trình cho một cụm CP."""
        if not self.channel.cache_ready:
            self.channel.build_cache(cp_coords_2d, cp_to_sns, zeta_sn_cp)

        if len(cluster_cp_indices) == 0:
            return {"trips": [], "N_k": 0, "pareto_set": [], "convergence": [], "best_solution": None}

        v0 = np.array(self.cfg.data_center_pos[:2], dtype=float)
        nodes_coords = np.vstack([v0, cp_coords_2d[cluster_cp_indices]])
        dist_mat = np.linalg.norm(nodes_coords[:, np.newaxis, :] - nodes_coords[np.newaxis, :, :], axis=-1)

        # Trích xuất bảng tra cục bộ cho cụm hiện tại (index 0 là v_0, 1..L_k là các CP trong cụm)
        global_nodes = [0] + [cp_id + 1 for cp_id in cluster_cp_indices]
        local_flight_mat = self.channel.flight_time_mat[np.ix_(global_nodes, global_nodes)]
        local_upload = np.array([0.0] + [self.channel.cp_upload_times[cid] for cid in cluster_cp_indices])
        local_offload = np.array([0.0] + [self.channel.cp_offload_times[cid] for cid in cluster_cp_indices])
        local_sn_cnt = np.array([0] + [self.channel.cp_sn_counts[cid] for cid in cluster_cp_indices])
        local_int_aoi = np.array([0.0] + [self.channel.cp_internal_aoi_sum[cid] for cid in cluster_cp_indices])

        # Bước 1: Khởi tạo Pheromone bằng AHP (Công thức 33)
        tau = self.initialize_pheromone_ahp(cluster_cp_indices, cp_coords_2d, cp_to_sns)
        L_k = len(cluster_cp_indices)
        pareto_set = []
        convergence_history = []
        best_overall_sol = None

        # Bước 2: Vòng lặp thế hệ ACO
        for it in range(self.cfg.aco_max_iter):
            ant_solutions = []

            for _ in range(self.cfg.num_ants):
                unvisited_local = set(range(1, L_k + 1))
                trips_global = []
                edges_traversed = set()

                while unvisited_local:
                    curr_trip_local = []
                    curr_node = 0

                    # Biến trạng thái gia số giúp kiểm tra ràng buộc C_1 và tính AoI trong O(1)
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
                                # Nếu ngay từ v_0 không có CP nào thỏa T_max, chọn CP tốn ít thời gian nhất để tránh lặp vô hạn
                                min_idx = int(np.argmin(trial_trip_times))
                                feasible_mask[min_idx] = True
                            else:
                                # Đóng chuyến bay hiện tại, quay về v_0 và tăng số chuyến N_k <- N_k + 1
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

                        # Tính Peak-AoI và Ave-AoI thử nghiệm bằng phép toán vector O(1)
                        trial_peaks = feas_up + feas_inter + feas_ret_flights + feas_off
                        new_sn_cnts = np.maximum(acc_sn_cnt + feas_cand_cnt, 1)
                        extra_wait = (
                            acc_sn_cnt * ((feas_step_flights if curr_node != 0 else 0.0) + feas_cand_up)
                            + feas_cand_int_aoi
                        )
                        trial_total_aois = (
                            acc_weighted_aoi + extra_wait + new_sn_cnts * (feas_ret_flights + feas_off)
                        )
                        trial_aves = trial_total_aois / new_sn_cnts

                        # Công thức (26) & (27): Hàm heuristic và xác suất chuyển tiếp
                        rt_vals = self.cfg.T_max - feas_trip_times
                        d_ijs = dist_mat[curr_node, feas_cands]
                        phi_ijs = self.cfg.k_heuristic * (
                            rt_vals * np.exp(-(trial_aves + trial_peaks) / 1000.0)
                        ) / d_ijs

                        tau_vals = tau[curr_node, feas_cands]
                        weights = (tau_vals ** self.cfg.alpha_pheromone) * (
                            np.maximum(phi_ijs, 1e-12) ** self.cfg.beta_heuristic
                        )
                        probs = weights / np.sum(weights)

                        chosen_pos = int(rng.choice(len(feas_cands), p=probs))
                        chosen_local = int(feas_cands[chosen_pos])

                        # Cập nhật trạng thái gia số sau khi bước sang chosen_local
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

            # Bước 3: Lọc nghiệm không bị trội và cập nhật tập Pareto (Công thức 42-47)
            iter_non_dominated = []
            for i, u_i in enumerate(ant_solutions):
                if not any(self._dominates(u_j, u_i) for j, u_j in enumerate(ant_solutions) if i != j):
                    iter_non_dominated.append(u_i)

            current_sol = iter_non_dominated[int(rng.integers(0, len(iter_non_dominated)))]

            for cand in iter_non_dominated:
                if not any(self._dominates(existing, cand) for existing in pareto_set):
                    pareto_set = [existing for existing in pareto_set if not self._dominates(cand, existing)]
                    pareto_set.append(cand)

            if len(pareto_set) > self.cfg.num_pos:
                pareto_set = self._prune_pareto_set_fdr(pareto_set)

            # Bước 4: Cập nhật Pheromone theo Công thức (34)-(39)
            delta_tau = np.zeros_like(tau)

            denom_local = (
                self.cfg.mu_1 * (current_sol["ave_aoi"] ** self.cfg.omega_1)
                + self.cfg.mu_2 * (current_sol["peak_aoi"] ** self.cfg.omega_2)
            )
            for (u_node, v_node) in current_sol["edges"]:
                delta_tau[u_node, v_node] += self.cfg.lambda_1 * (1.0 / denom_local)

            for p_sol in pareto_set:
                denom_p = (
                    self.cfg.mu_1 * (p_sol["ave_aoi"] ** self.cfg.omega_1)
                    + self.cfg.mu_2 * (p_sol["peak_aoi"] ** self.cfg.omega_2)
                )
                for (u_node, v_node) in p_sol["edges"]:
                    delta_tau[u_node, v_node] += self.cfg.lambda_2 * (1.0 / denom_p)

            tau = (1.0 - self.cfg.rho_evap) * tau + delta_tau

            best_iter = min(ant_solutions, key=lambda x: x["ave_aoi"] + x["peak_aoi"])
            if best_overall_sol is None or (
                best_iter["ave_aoi"] + best_iter["peak_aoi"]
                < best_overall_sol["ave_aoi"] + best_overall_sol["peak_aoi"]
            ):
                best_overall_sol = best_iter

            convergence_history.append({
                "iteration": it + 1,
                "best_path_value": best_overall_sol["path_planning_value"],
                "best_ave_aoi": best_overall_sol["ave_aoi"],
                "best_peak_aoi": best_overall_sol["peak_aoi"],
                "pareto_size": len(pareto_set)
            })

        return {
            "trips": best_overall_sol["trips"],
            "N_k": len(best_overall_sol["trips"]),
            "pareto_set": pareto_set,
            "convergence": convergence_history,
            "best_solution": best_overall_sol
        }