# src/channel_aoi.py
import numpy as np
from src.config import SimulationConfig


class ChannelAndAoIModel:
    """Mô hình kênh truyền không đối đất (LoS/NLoS) và đánh giá AoI đa UAV.

    Hỗ trợ hai chế độ:
    - Mặc định (self.sensor_params is None): dùng giá trị vô hướng từ SimulationConfig.
    - Không đồng nhất (đã gọi set_sensor_channel_params): dùng mảng tham số riêng (shape=(M,))
      cho từng sensor sinh từ configs/config.json qua src/topology.py.

    Đồng thời duy trì cache tiền tính (build_cache / precompute_flight_times) để tăng tốc
    cho SCADC, CUKK-Means và AOTPACO.
    """

    def __init__(self, cfg: SimulationConfig):
        self.cfg = cfg
        self.sensor_params: dict | None = None
        self.R_off: float = self._compute_offloading_rate()

        # Trạng thái cache cho SCADC / CUKK-Means / AOTPACO
        self.cache_ready: bool = False
        self.flight_time_mat: np.ndarray | None = None
        self.cp_upload_times: np.ndarray | None = None
        self.cp_offload_times: np.ndarray | None = None
        self.cp_sn_counts: np.ndarray | None = None
        self.cp_internal_aoi_sum: np.ndarray | None = None
        self.cp_sns_lists: dict[int, list[int]] = {}
        self.cp_sns_zetas: dict[int, list[float]] = {}

    def set_sensor_channel_params(self, sensor_params: dict | None) -> None:
        """Gắn bộ tham số kênh truyền & công suất phát riêng cho từng sensor ở seed hiện tại."""
        self.sensor_params = sensor_params
        self.R_off = self._compute_offloading_rate()
        self.cache_ready = False

    def _path_loss(
        self,
        d: np.ndarray,
        delta: np.ndarray | float,
        f_c: np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Tính suy hao đường truyền = FSPL(d, f_c) * hệ số che chắn bổ sung delta."""
        freq = self.cfg.f_c if f_c is None else f_c
        free_space = (4.0 * np.pi * freq * d / self.cfg.c_light) ** 2
        return free_space * delta

    def _scalar_or_cfg(self, key: str, fallback: float) -> float:
        """Nếu tham số đồng nhất trên toàn bộ M sensor (cố định hoặc per_scenario) thì lấy arr[0];
        ngược lại (per_sensor) giữ giá trị tham chiếu trong self.cfg cho liên kết UAV -> v_0."""
        if self.sensor_params is None or key not in self.sensor_params:
            return float(fallback)
        arr = np.asarray(self.sensor_params[key], dtype=float)
        if arr.size > 0 and np.allclose(arr, arr[0], rtol=1e-9, atol=1e-12):
            return float(arr[0])
        return float(fallback)

    def _compute_offloading_rate(self) -> float:
        """Tốc độ xả dữ liệu từ UAV (bay treo ở độ cao h trên v_0) về trung tâm dữ liệu v_0."""
        B = self._scalar_or_cfg("bandwidth", self.cfg.B)
        f_c = self._scalar_or_cfg("carrier_freq", self.cfg.f_c)
        beta_db = self._scalar_or_cfg("beta_db", self.cfg.beta_db)
        delta_0_db = self._scalar_or_cfg("delta_los_db", self.cfg.delta_0_db)
        sigma2_dbm = self._scalar_or_cfg("noise_power_dbm", self.cfg.sigma2_dbm)

        beta = 10.0 ** (beta_db / 10.0)
        delta_0 = 10.0 ** (delta_0_db / 10.0)
        sigma2 = 10.0 ** ((sigma2_dbm - 30.0) / 10.0)

        L_los_h = self._path_loss(np.array(self.cfg.h, dtype=float), delta_0, f_c=f_c)
        snr = (beta * self.cfg.P_o) / (L_los_h * sigma2)
        return float(B * np.log2(1.0 + snr))

    def compute_uploading_time_matrix(
        self,
        sn_coords_2d: np.ndarray,
        cp_coords_2d: np.ndarray,
        sn_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        """Tính ma trận thời gian upload kỳ vọng zeta (shape: [M_src, L]) từ mỗi SN tới mỗi CP."""
        sn_xy = np.asarray(sn_coords_2d, dtype=float)[:, :2]
        cp_xy = np.asarray(cp_coords_2d, dtype=float)[:, :2]
        M_src = sn_xy.shape[0]
        L_dst = cp_xy.shape[0]

        if M_src == 0 or L_dst == 0:
            return np.zeros((M_src, L_dst), dtype=float)

        h = self.cfg.h
        diff = sn_xy[:, None, :] - cp_xy[None, :, :]
        d_ml = np.sqrt(np.sum(diff ** 2, axis=-1) + h ** 2)
        theta = (180.0 / np.pi) * np.arcsin(np.clip(h / d_ml, -1.0, 1.0))

        if self.sensor_params is not None:
            sp = self.sensor_params
            total_len = len(sp["P_u"])
            if sn_indices is not None:
                idx = np.asarray(sn_indices, dtype=int)
            elif M_src == total_len:
                idx = None
            else:
                raise ValueError(
                    f"Số sensor ({M_src}) không khớp độ dài sensor_params ({total_len}). "
                    "Hãy truyền thêm sn_indices nếu chỉ tính trên một tập con."
                )

            def _col(key: str) -> np.ndarray:
                arr = np.asarray(sp[key], dtype=float)
                return (arr if idx is None else arr[idx])[:, None]

            env_a = _col("env_a")
            env_b = _col("env_b")
            delta_0 = 10.0 ** (_col("delta_los_db") / 10.0)
            delta_1 = 10.0 ** (_col("delta_nlos_db") / 10.0)
            beta = 10.0 ** (_col("beta_db") / 10.0)
            P_u = _col("P_u")
            sigma2 = _col("noise_power_w")
            B = _col("bandwidth")
            f_c = _col("carrier_freq")
            w_m = _col("data_size_bits")
        else:
            env_a = self.cfg.env_a
            env_b = self.cfg.env_b
            delta_0 = self.cfg.delta_0
            delta_1 = self.cfg.delta_1
            beta = self.cfg.beta
            P_u = self.cfg.P_u
            sigma2 = self.cfg.sigma2
            B = self.cfg.B
            f_c = self.cfg.f_c
            w_m = self.cfg.w_m

        p_los = 1.0 / (1.0 + env_a * np.exp(-env_b * (theta - env_a)))
        p_nlos = 1.0 - p_los

        L_los = self._path_loss(d_ml, delta_0, f_c=f_c)
        L_nlos = self._path_loss(d_ml, delta_1, f_c=f_c)

        R_los = B * np.log2(1.0 + (beta * P_u) / (L_los * sigma2))
        R_nlos = B * np.log2(1.0 + (beta * P_u) / (L_nlos * sigma2))

        eps = 1e-12
        return p_los * (w_m / np.maximum(R_los, eps)) + p_nlos * (w_m / np.maximum(R_nlos, eps))

    def precompute_flight_times(self, cp_coords_2d: np.ndarray) -> np.ndarray:
        """Tạo ma trận thời gian bay (L+1, L+1), trong đó chỉ số 0 là v_0 và l+1 là CP thứ l."""
        v0 = np.asarray(self.cfg.data_center_pos, dtype=float)[:2].reshape(1, 2)
        cp_xy = np.asarray(cp_coords_2d, dtype=float)[:, :2]
        nodes = np.vstack([v0, cp_xy]) if len(cp_xy) > 0 else v0
        diff = nodes[:, None, :] - nodes[None, :, :]
        mat = np.sqrt(np.sum(diff ** 2, axis=-1)) / max(self.cfg.v_uav, 1e-6)
        self.flight_time_mat = mat
        return mat

    def build_cache(
        self,
        cp_coords_2d: np.ndarray,
        cp_to_sns: dict[int, list[int]],
        zeta_sn_cp: np.ndarray,
    ) -> None:
        """Tiền tính ma trận thời gian bay và thông số từng CP để tăng tốc ACO/CUKK-Means."""
        cp_xy = np.asarray(cp_coords_2d, dtype=float)[:, :2]
        num_cps = len(cp_xy)
        self.precompute_flight_times(cp_xy)

        has_bits_arr = (
            self.sensor_params is not None and "data_size_bits" in self.sensor_params
        )
        bits_arr = (
            np.asarray(self.sensor_params["data_size_bits"], dtype=float)
            if has_bits_arr else None
        )
        r_off = max(self.R_off, 1e-12)

        cp_upload = np.zeros(num_cps, dtype=float)
        cp_offload = np.zeros(num_cps, dtype=float)
        cp_counts = np.zeros(num_cps, dtype=int)
        cp_internal = np.zeros(num_cps, dtype=float)
        cp_lists: dict[int, list[int]] = {}
        cp_zetas: dict[int, list[float]] = {}

        for l in range(num_cps):
            sn_list = list(cp_to_sns.get(l, []))
            zetas = [float(zeta_sn_cp[sn, l]) for sn in sn_list]

            cp_lists[l] = sn_list
            cp_zetas[l] = zetas
            cp_counts[l] = len(sn_list)
            cp_upload[l] = float(sum(zetas))

            if bits_arr is not None and sn_list:
                total_bits = float(np.sum(bits_arr[sn_list]))
            else:
                total_bits = len(sn_list) * float(self.cfg.w_m)
            cp_offload[l] = total_bits / r_off

            # Tổng (t_cp - t_start_i) của các SN trong CP thứ l = sum((i+1) * z_i)
            cp_internal[l] = float(sum((i + 1) * z for i, z in enumerate(zetas)))

        self.cp_upload_times = cp_upload
        self.cp_offload_times = cp_offload
        self.cp_sn_counts = cp_counts
        self.cp_internal_aoi_sum = cp_internal
        self.cp_sns_lists = cp_lists
        self.cp_sns_zetas = cp_zetas
        self.cache_ready = True

    def _flight_time(self, p1: np.ndarray, p2: np.ndarray) -> float:
        return float(np.linalg.norm(p1[:2] - p2[:2]) / max(self.cfg.v_uav, 1e-6))

    def evaluate_round_trip(
        self,
        trip_cp_indices: list[int],
        cp_coords_2d: np.ndarray,
        cp_to_sns: dict[int, list[int]],
        zeta_sn_cp: np.ndarray,
    ) -> dict:
        """Đánh giá một chuyến bay vòng (v_0 -> các CP -> v_0), tự động dùng cache nếu có."""
        if not trip_cp_indices:
            return {
                "trip_time": 0.0,
                "flight_time": 0.0,
                "upload_time": 0.0,
                "offload_time": 0.0,
                "sn_aois": [],
                "peak_aoi": 0.0,
            }

        use_cache = (
            self.cache_ready
            and self.flight_time_mat is not None
            and self.cp_upload_times is not None
            and self.cp_offload_times is not None
            and len(self.cp_upload_times) == len(cp_coords_2d)
        )

        if use_cache:
            ft_mat = self.flight_time_mat
            leg_flights = [float(ft_mat[0, trip_cp_indices[0] + 1])]
            for i in range(len(trip_cp_indices) - 1):
                leg_flights.append(
                    float(ft_mat[trip_cp_indices[i] + 1, trip_cp_indices[i + 1] + 1])
                )
            leg_flights.append(float(ft_mat[trip_cp_indices[-1] + 1, 0]))
            flight_time = float(sum(leg_flights))
            upload_time = float(sum(self.cp_upload_times[c] for c in trip_cp_indices))
            offload_time = float(sum(self.cp_offload_times[c] for c in trip_cp_indices))
            trip_time = flight_time + upload_time + offload_time

            sn_aois: list[float] = []
            cur_time = 0.0
            for i, cp_idx in enumerate(trip_cp_indices):
                cur_time += leg_flights[i]
                for z in self.cp_sns_zetas[cp_idx]:
                    sn_aois.append(float(trip_time - cur_time))
                    cur_time += z
        else:
            v0 = np.asarray(self.cfg.data_center_pos, dtype=float)[:2]
            cp_xy = np.asarray(cp_coords_2d, dtype=float)[:, :2]
            num_cps = len(trip_cp_indices)

            leg_flights = [self._flight_time(v0, cp_xy[trip_cp_indices[0]])]
            for i in range(num_cps - 1):
                c_cur = trip_cp_indices[i]
                c_nxt = trip_cp_indices[i + 1]
                leg_flights.append(self._flight_time(cp_xy[c_cur], cp_xy[c_nxt]))
            leg_flights.append(self._flight_time(cp_xy[trip_cp_indices[-1]], v0))
            flight_time = float(sum(leg_flights))

            has_bits_arr = (
                self.sensor_params is not None and "data_size_bits" in self.sensor_params
            )
            bits_arr = (
                np.asarray(self.sensor_params["data_size_bits"], dtype=float)
                if has_bits_arr else None
            )

            upload_time = 0.0
            total_bits = 0.0
            for cp_idx in trip_cp_indices:
                sn_list = cp_to_sns.get(cp_idx, [])
                if len(sn_list) == 0:
                    continue
                upload_time += float(np.sum(zeta_sn_cp[sn_list, cp_idx]))
                if bits_arr is not None:
                    total_bits += float(np.sum(bits_arr[sn_list]))
                else:
                    total_bits += len(sn_list) * float(self.cfg.w_m)

            offload_time = float(total_bits / max(self.R_off, 1e-12))
            trip_time = flight_time + upload_time + offload_time

            sn_aois = []
            cur_time = 0.0
            for i, cp_idx in enumerate(trip_cp_indices):
                cur_time += leg_flights[i]
                for sn_id in cp_to_sns.get(cp_idx, []):
                    sn_aois.append(float(trip_time - cur_time))
                    cur_time += float(zeta_sn_cp[sn_id, cp_idx])

        peak_aoi = float(max(sn_aois)) if sn_aois else 0.0
        return {
            "trip_time": float(trip_time),
            "flight_time": flight_time,
            "upload_time": upload_time,
            "offload_time": offload_time,
            "sn_aois": sn_aois,
            "peak_aoi": peak_aoi,
        }

    def evaluate_multi_uav_trajectories(
        self,
        uav_trajectories: dict,
        cp_coords_2d: np.ndarray,
        cp_to_sns: dict[int, list[int]],
        zeta_sn_cp: np.ndarray,
    ) -> dict:
        """Tổng hợp chỉ số hiệu năng trên toàn bộ đội UAV và tất cả các chuyến bay."""
        all_sn_aois: list[float] = []
        total_flight_time = 0.0
        total_upload_time = 0.0
        total_offload_time = 0.0
        max_trip_time = 0.0

        if uav_trajectories:
            for _, trips in uav_trajectories.items():
                for trip in trips:
                    if not trip:
                        continue
                    res = self.evaluate_round_trip(trip, cp_coords_2d, cp_to_sns, zeta_sn_cp)
                    total_flight_time += res["flight_time"]
                    total_upload_time += res["upload_time"]
                    total_offload_time += res["offload_time"]
                    if res["trip_time"] > max_trip_time:
                        max_trip_time = res["trip_time"]
                    all_sn_aois.extend(res["sn_aois"])

        ave_aoi = float(np.mean(all_sn_aois)) if all_sn_aois else 0.0
        peak_aoi = float(np.max(all_sn_aois)) if all_sn_aois else 0.0

        return {
            "ave_aoi": ave_aoi,
            "peak_aoi": peak_aoi,
            "total_flight_time": float(total_flight_time),
            "total_upload_time": float(total_upload_time),
            "total_offload_time": float(total_offload_time),
            "max_trip_time": float(max_trip_time),
            "all_sn_aois": all_sn_aois,
        }