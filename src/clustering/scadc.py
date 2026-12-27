# scadc.py
import numpy as np
from scipy.optimize import minimize
from src.config import SimulationConfig
from src.channel_aoi import ChannelAndAoIModel

class SCADCClustering:
    def __init__(self, cfg: SimulationConfig, channel_model: ChannelAndAoIModel):
        self.cfg = cfg
        self.channel = channel_model

    def run(self, sn_spacetime: np.ndarray) -> dict:
        """Thực thi Algorithm 1 (SCADC) tìm vị trí các CP và liên kết SN-CP."""
        M = sn_spacetime.shape[0]
        sn_2d = sn_spacetime[:, :2]
        sn_z = sn_spacetime[:, 2]

        # Công thức (15) & (16): Khoảng cách không gian và thời gian
        diff_2d = sn_2d[:, np.newaxis, :] - sn_2d[np.newaxis, :, :]
        dist_spatial = np.sqrt(np.sum(diff_2d ** 2, axis=-1))
        dist_temporal = np.abs(sn_z[:, np.newaxis] - sn_z[np.newaxis, :])

        # Công thức (17): Tập lân cận N(v_m) và điều kiện Core Object (18c)
        adj_matrix = (dist_spatial <= self.cfg.eps_spatial) & (dist_temporal <= self.cfg.eps_temporal)
        np.fill_diagonal(adj_matrix, False)
        rho_counts = np.sum(adj_matrix, axis=1)
        core_mask = rho_counts >= self.cfg.min_pts

        rho_plus = adj_matrix.copy()
        np.fill_diagonal(rho_plus, True)

        # Công thức (19): Ma trận độ tương đồng zeta'_{m,l}
        zeta_ml = self.channel.compute_uploading_time_matrix(sn_2d, sn_2d)
        zeta_prime = -zeta_ml.copy()
        for l in range(M):
            if core_mask[l]:
                zeta_prime[l, l] = -zeta_ml[l, l] - self.cfg.theta_penalty
            else:
                zeta_prime[l, l] = -1e6

        zeta_prime_masked = np.where(rho_plus, zeta_prime, -1e6)

        # Công thức (20) & (21): Truyền thông điệp gamma và alpha có giảm chấn hội tụ
        gamma = np.zeros((M, M), dtype=float)
        alpha = np.zeros((M, M), dtype=float)
        damp = self.cfg.scadc_damping

        for _ in range(self.cfg.scadc_max_iter):
            prev_gamma = gamma.copy()
            prev_alpha = alpha.copy()

            # Cập nhật alpha theo Công thức (21)
            sum_zg = zeta_prime_masked + gamma
            new_alpha = np.zeros_like(alpha)
            for m in range(M):
                neighbors = np.where(rho_plus[m])[0]
                for l in neighbors:
                    other_neighbors = neighbors[neighbors != l]
                    max_val = float(np.max(sum_zg[m, other_neighbors])) if len(other_neighbors) > 0 else 0.0
                    new_alpha[m, l] = zeta_prime_masked[m, l] - max_val

            alpha = damp * prev_alpha + (1.0 - damp) * new_alpha

            # Cập nhật gamma theo Công thức (20)
            pos_alpha = np.maximum(alpha, 0.0)
            np.fill_diagonal(pos_alpha, 0.0)
            pos_alpha_in_rho = np.where(adj_matrix.T, pos_alpha, 0.0)
            sum_pos_alpha = np.sum(pos_alpha_in_rho, axis=0)

            new_gamma = np.zeros_like(gamma)
            for l in range(M):
                new_gamma[l, l] = sum_pos_alpha[l]
                neighbors_of_l = np.where(adj_matrix[l])[0]
                for m in neighbors_of_l:
                    excl_sum = sum_pos_alpha[l] - max(alpha[m, l], 0.0)
                    new_gamma[m, l] = min(0.0, alpha[l, l] + excl_sum)

            gamma = damp * prev_gamma + (1.0 - damp) * new_gamma

            if np.max(np.abs(gamma - prev_gamma)) < 1e-4 and np.max(np.abs(alpha - prev_alpha)) < 1e-4:
                break

        # Công thức (22): Xác định tập đầu cụm L
        diag_criterion = np.diag(gamma) + np.diag(alpha)
        head_indices = np.where((diag_criterion > 0.0) & core_mask)[0].tolist()
        if not head_indices:
            head_indices = [int(np.argmax(diag_criterion))]

        assigned_head_idx = np.argmin(zeta_ml[:, head_indices], axis=1)

        raw_clusters = {}
        for m in range(M):
            c_id = int(assigned_head_idx[m])
            raw_clusters.setdefault(c_id, []).append(m)

        cp_to_sns = {}
        cp_coords_list = []
        lambda_matrix = np.zeros((M, len(raw_clusters)), dtype=int)

        # Cập nhật vị trí tối ưu w_l(t) của mỗi CP (cực tiểu hóa khoảng cách tới SN xa nhất trong cụm)
        for new_l, (_, sn_list) in enumerate(sorted(raw_clusters.items())):
            cp_to_sns[new_l] = sn_list
            for m in sn_list:
                lambda_matrix[m, new_l] = 1

            cluster_pts = sn_2d[sn_list]
            if len(cluster_pts) == 1:
                opt_xy = cluster_pts[0].copy()
            elif len(cluster_pts) == 2:
                opt_xy = np.mean(cluster_pts, axis=0)
            else:
                centroid = np.mean(cluster_pts, axis=0)
                def max_dist_obj(xy):
                    return float(np.max(np.linalg.norm(cluster_pts - xy, axis=1)))
                res = minimize(max_dist_obj, centroid, method="Nelder-Mead")
                opt_xy = res.x if res.success else centroid

            cp_coords_list.append(opt_xy)

        cp_coords_2d = np.array(cp_coords_list, dtype=float)
        zeta_sn_cp = self.channel.compute_uploading_time_matrix(sn_2d, cp_coords_2d)

        # Khởi tạo ngay bảng tra O(1) cho mô-đun kênh truyền
        self.channel.build_cache(cp_coords_2d, cp_to_sns, zeta_sn_cp)

        return {
            "L": len(cp_coords_2d),
            "cp_coords_2d": cp_coords_2d,
            "lambda_matrix": lambda_matrix,
            "cp_to_sns": cp_to_sns,
            "zeta_sn_cp": zeta_sn_cp
        }