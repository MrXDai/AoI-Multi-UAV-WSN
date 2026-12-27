# cukk_means.py
import numpy as np
from src.config import SimulationConfig
from src.channel_aoi import ChannelAndAoIModel
from src.solvers.aotpaco import AOTPACOSolver

class CUKKMeansPlanner:
    def __init__(self, cfg: SimulationConfig, channel_model: ChannelAndAoIModel,
                 aco_solver: AOTPACOSolver):
        self.cfg = cfg
        self.channel = channel_model
        self.aco = aco_solver

    def _rbf_kernel(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        diff = X[:, np.newaxis, :] - Y[np.newaxis, :, :]
        dist_sq = np.sum(diff ** 2, axis=-1)
        return np.exp(-self.cfg.kernel_gamma * dist_sq)

    def _kernel_kmeans_step1(self, cp_coords_2d: np.ndarray, K: int,
                             rng: np.random.Generator) -> np.ndarray:
        """Step 1 của Algorithm 2: Phân cụm các CP trong không gian Kernel theo Công thức (23)-(25)."""
        L = cp_coords_2d.shape[0]
        K_eff = max(1, min(K, L))
        if K_eff >= L:
            eta = np.zeros((L, K), dtype=int)
            for l in range(L):
                eta[l, l] = 1
            return eta

        v0 = np.array(self.cfg.data_center_pos[:2], dtype=float)[np.newaxis, :]
        all_pts = np.vstack([cp_coords_2d, v0])
        K_mat = self._rbf_kernel(all_pts, all_pts)

        # Khởi tạo chia đều L điểm vào K_eff cụm để tránh cụm rỗng ngay từ đầu
        labels = np.arange(L) % K_eff
        rng.shuffle(labels)

        for _ in range(self.cfg.cukk_max_iter):
            dist_sq_matrix = np.zeros((L, K_eff), dtype=float)

            for k in range(K_eff):
                members = np.where(labels == k)[0].tolist()
                ext_indices = members + [L]
                denom = float(len(ext_indices))

                k_ll = np.diag(K_mat)[:L]
                cross_term = (2.0 / denom) * np.sum(K_mat[:L][:, ext_indices], axis=1)
                center_norm = (1.0 / (denom ** 2)) * np.sum(K_mat[np.ix_(ext_indices, ext_indices)])
                dist_sq_matrix[:, k] = k_ll - cross_term + center_norm

            new_labels = np.argmin(dist_sq_matrix, axis=1)

            # Đảm bảo không có UAV nào bị bỏ trống nhiệm vụ khi K <= L
            min_dists = np.min(dist_sq_matrix, axis=1)
            used_pts = set()
            for k in range(K_eff):
                if not np.any(new_labels == k):
                    candidates = np.argsort(min_dists)[::-1]
                    for cid in candidates:
                        cid_int = int(cid)
                        if cid_int not in used_pts:
                            new_labels[cid_int] = k
                            used_pts.add(cid_int)
                            break

            if np.array_equal(new_labels, labels):
                break
            labels = new_labels

        eta = np.zeros((L, K), dtype=int)
        eta[np.arange(L), labels] = 1
        return eta

    def _greedy_hamiltonian_trip(self, cluster_cps: list, cp_coords_2d: np.ndarray) -> list:
        if not cluster_cps:
            return []
        unvisited = set(cluster_cps)
        curr_pos = np.array(self.cfg.data_center_pos[:2], dtype=float)
        ordered_trip = []

        while unvisited:
            next_cp = min(
                unvisited,
                key=lambda cid: float(np.linalg.norm(cp_coords_2d[cid] - curr_pos))
            )
            ordered_trip.append(next_cp)
            curr_pos = cp_coords_2d[next_cp]
            unvisited.remove(next_cp)

        return ordered_trip

    def run(self, cp_coords_2d: np.ndarray, cp_to_sns: dict, zeta_sn_cp: np.ndarray,
            total_M: int, rng: np.random.Generator) -> dict:
        """Thực thi Algorithm 2 (CUKK-Means) kết hợp gọi Algorithm 3 (AOTPACO)."""
        if not self.channel.cache_ready:
            self.channel.build_cache(cp_coords_2d, cp_to_sns, zeta_sn_cp)

        L = cp_coords_2d.shape[0]
        if self.cfg.fixed_K is not None:
            K = max(1, int(self.cfg.fixed_K))
            eta = self._kernel_kmeans_step1(cp_coords_2d, K, rng)
        else:
            K = 1
            while True:
                eta = self._kernel_kmeans_step1(cp_coords_2d, K, rng)
                max_hp_time = 0.0
                for k in range(K):
                    cluster_cps = np.where(eta[:, k] == 1)[0].tolist()
                    hp_trip = self._greedy_hamiltonian_trip(cluster_cps, cp_coords_2d)
                    res_hp = self.channel.evaluate_round_trip(hp_trip)
                    if res_hp["trip_time"] > max_hp_time:
                        max_hp_time = res_hp["trip_time"]

                if max_hp_time <= self.cfg.T_max or K >= L:
                    break
                K += 1

        uav_trajectories = {}
        uav_round_trips_count = {}
        uav_convergence_logs = {}
        uav_sn_counts = {}

        for k in range(K):
            cluster_cps = np.where(eta[:, k] == 1)[0].tolist()
            uav_sn_counts[k] = int(sum(len(cp_to_sns.get(cid, [])) for cid in cluster_cps))
            aco_res = self.aco.optimize_cluster_trajectory(
                cluster_cps, cp_coords_2d, cp_to_sns, zeta_sn_cp, total_M, rng
            )
            uav_trajectories[k] = aco_res["trips"]
            uav_round_trips_count[k] = aco_res["N_k"]
            uav_convergence_logs[k] = aco_res["convergence"]

        eval_summary = self.channel.evaluate_multi_uav_trajectories(
            uav_trajectories, cp_coords_2d, cp_to_sns, zeta_sn_cp
        )

        return {
            "K": K,
            "eta_matrix": eta,
            "uav_trajectories": uav_trajectories,
            "uav_round_trips_count": uav_round_trips_count,
            "uav_convergence_logs": uav_convergence_logs,
            "uav_sn_counts": uav_sn_counts,
            "eval_summary": eval_summary
        }