# config.py
import json
from pathlib import Path
from src.topology import resolve_point
from dataclasses import dataclass
from typing import Optional

@dataclass
class SimulationConfig:
    # 1. Tham số không gian và mạng cảm biến (Table I)
    area_size: float = 1000.0                 # Kích thước vùng mạng 1000m x 1000m
    data_center_pos: tuple = (0.0, 0.0, 0.0)  # Vị trí trung tâm dữ liệu v_0
    M: int = 80                               # Số lượng nút cảm biến (SNs)
    h: float = 50.0                           # Độ cao bay cố định của UAV (m)
    v_uav: float = 20.0                       # Vận tốc bay của UAV V_k (m/s)
    T_max: float = 750.0                      # Thời gian hoạt động tối đa mỗi chuyến (s)
    fixed_K: int | None = None                # Để None để Algorithm 2 tự tăng K từ 1 cho đến khi thỏa T_max

    # 2. Tham số kênh truyền vô tuyến (Table I & Section III-B)
    w_m: float = 20e6                         # Kích thước gói tin (20 Mbits)
    B: float = 1e6                            # Băng thông hệ thống (1 MHz)
    sigma2_dbm: float = -100.0                # Công suất nhiễu (-100 dBm)
    f_c: float = 2e9                          # Tần số sóng mang (2 GHz)
    c_light: float = 3e8                      # Vận tốc ánh sáng (3x10^8 m/s)
    env_a: float = 9.61                       # Hằng số môi trường a
    env_b: float = 0.16                       # Hằng số môi trường b
    beta_db: float = 0.0                      # Độ lợi kênh tại d_0 = 1m
    delta_0_db: float = 0.0                   # Suy hao phụ trội đường truyền LoS (0 dB)
    delta_1_db: float = 3.0                   # Suy hao phụ trội đường truyền NLoS (3 dB)
    P_u: float = 0.1                          # Công suất phát của SN (W)
    P_o: float = 1.0                          # Công suất phát offload của UAV (W)

    # 3. Tham số thuật toán 1: SCADC (Section V-A)
    eps_spatial: float = 250.0                # Bán kính lân cận không gian epsilon_1 (m)
    eps_temporal: float = 50.0                # Bán kính lân cận thời gian epsilon_2 (s)
    min_pts: int = 2                          # Ngưỡng số điểm cốt lõi MinPts
    theta_penalty: float = 2.5                # Trọng số phạt tạo tâm cụm theta trong Eq. (18), (19)
    scadc_max_iter: int = 100                 # Số vòng lặp truyền thông điệp tối đa t_max
    scadc_damping: float = 0.5                # Hệ số giảm chấn khi cập nhật alpha, gamma (bài báo cập nhật trực tiếp, không dùng hệ số giảm chấn)

    # 4. Tham số thuật toán 2: CUKK-Means (Section V-B)
    kernel_gamma: float = 1e-5                # Tham số gamma cho hàm nhân RBF
    cukk_max_iter: int = 100                  # Số vòng lặp hội tụ tâm cụm Kernel K-Means

    # 5. Tham số thuật toán 3: AOTPACO / NSGA-II / Hybrid (Section V-C & Section VI)
    num_ants: int = 50                        # Số lượng kiến m = 50
    aco_max_iter: int = 200                   # Số vòng lặp tối đa t_max = 200
    alpha_pheromone: float = 1.0              # Trọng số pheromone a = 1
    beta_heuristic: float = 5.0               # Trọng số heuristic b = 5
    rho_evap: float = 0.1                     # Hệ số bay hơi pheromone rho = 0.1
    k_heuristic: float = 1.0                  # Hệ số điều chỉnh hàm heuristic k trong Eq. (27)
    ahp_a: float = 2.0                        # Mức độ quan trọng khoảng cách so với dữ liệu Eq. (28)
    lambda_1: float = 0.6                     # Trọng số nghiệm cục bộ trong Eq. (35)
    lambda_2: float = 0.4                     # Trọng số nghiệm Pareto trong Eq. (35)
    omega_1: float = 0.5                      # Trọng số mũ của Ave-AoI trong Eq. (36), (38)
    omega_2: float = 0.5                      # Trọng số mũ của Peak-AoI trong Eq. (36), (38)
    mu_1: float = 1.0                         # Hệ số điều chỉnh Ave-AoI trong Eq. (36), (38)
    mu_2: float = 1.0                         # Hệ số điều chỉnh Peak-AoI trong Eq. (36), (38)
    num_pos: int = 15                         # Dung lượng tối đa tập Pareto Num_Pos
    solver_type: str = "AOTPACO"              # Chọn: "AOTPACO", "NSGA2", hoặc "HYBRID_ACO_GA"
    ga_crossover_prob: float = 0.85           # Xác suất lai ghép OX cho NSGA-II / Hybrid
    ga_mutation_prob: float = 0.20            # Xác suất đột biến cho NSGA-II / Hybrid

    # 6. Tham số mở rộng cho AC-AOTPACO
    ac_rho_max: float = 0.25
    ac_rho_min: float = 0.05
    ac_beta_start: float = 6.0
    ac_beta_end: float = 3.0
    ac_beta_sigmoid_k: float = 8.0
    ac_beta_sigmoid_mid: float = 0.5
    ac_logistic_r: float = 3.99
    ac_chaos_min: float = 0.02
    ac_chaos_max: float = 0.25
    ac_stagnation_patience: int = 10
    ac_tau_min: float = 1e-3
    ac_tau_max: float = 10.0

    @property
    def sigma2(self) -> float:
        return 10.0 ** ((self.sigma2_dbm - 30.0) / 10.0)

    @property
    def beta(self) -> float:
        return 10.0 ** (self.beta_db / 10.0)

    @property
    def delta_0(self) -> float:
        return 10.0 ** (self.delta_0_db / 10.0)

    @property
    def delta_1(self) -> float:
        return 10.0 ** (self.delta_1_db / 10.0)

def _spec_to_scalar(spec) -> float:
    """Lấy trung điểm nếu tham số là miền [min, max], dùng làm mặc định cho cfg."""
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        return 0.5 * (float(spec[0]) + float(spec[1]))
    return float(spec)


def load_experiment_config(
    json_path: str | Path = "configs/config.json",
    fixed_K: int | None = None,
):
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    env, uav, ch = raw["environment"], raw["uav"], raw["sensor_and_channel"]
    sc, ck, ac = raw["scadc"], raw["cukk_means"], raw["aotpaco"]
    ac_ext = raw.get("ac_aotpaco", {})
    solver_type = str(raw.get("solver_type", "AOTPACO")).strip().upper()

    W, H = float(env["area_width"]), float(env["area_height"])
    v0 = resolve_point(env["data_center_pos"], W, H)

    cfg = SimulationConfig(
        area_size=max(W, H),
        data_center_pos=v0,
        M=int(env["M"]),
        h=float(uav["uav_height"]),
        v_uav=float(uav["uav_speed"]),
        T_max=float(uav["T_max"]),
        fixed_K=fixed_K,
        w_m=_spec_to_scalar(ch["data_size_bits"]),
        B=_spec_to_scalar(ch["bandwidth"]),
        sigma2_dbm=_spec_to_scalar(ch["noise_power_dbm"]),
        f_c=_spec_to_scalar(ch["carrier_freq"]),
        env_a=_spec_to_scalar(ch["env_a"]),
        env_b=_spec_to_scalar(ch["env_b"]),
        beta_db=_spec_to_scalar(ch["beta_db"]),
        delta_0_db=_spec_to_scalar(ch["delta_los_db"]),
        delta_1_db=_spec_to_scalar(ch["delta_nlos_db"]),
        P_u=_spec_to_scalar(ch["P_u"]),
        P_o=float(uav["P_o"]),
        eps_spatial=float(sc["eps_spatial"]),
        eps_temporal=float(sc["eps_temporal"]),
        min_pts=int(sc["min_pts"]),
        theta_penalty=float(sc["theta_penalty"]),
        scadc_max_iter=int(sc["scadc_max_iter"]),
        scadc_damping=float(sc["scadc_damping"]),
        kernel_gamma=float(ck["kernel_gamma"]),
        cukk_max_iter=int(ck["cukk_max_iter"]),
        num_ants=int(ac["num_ants"]),
        aco_max_iter=int(ac["aco_max_iter"]),
        alpha_pheromone=float(ac["alpha_pheromone"]),
        beta_heuristic=float(ac["beta_heuristic"]),
        rho_evap=float(ac["rho_evap"]),
        k_heuristic=float(ac["k_heuristic"]),
        ahp_a=float(ac["a_ahp"]),
        lambda_1=float(ac["lambda_1"]),
        lambda_2=float(ac["lambda_2"]),
        omega_1=float(ac["omega_1"]),
        omega_2=float(ac["omega_2"]),
        mu_1=float(ac["mu_1"]),
        mu_2=float(ac["mu_2"]),
        num_pos=int(ac["num_pos"]),
        solver_type=solver_type,
        ac_rho_max=float(ac_ext.get("rho_max", 0.25)),
        ac_rho_min=float(ac_ext.get("rho_min", 0.05)),
        ac_beta_start=float(ac_ext.get("beta_start", 6.0)),
        ac_beta_end=float(ac_ext.get("beta_end", 3.0)),
        ac_beta_sigmoid_k=float(ac_ext.get("beta_sigmoid_k", 8.0)),
        ac_beta_sigmoid_mid=float(ac_ext.get("beta_sigmoid_mid", 0.5)),
        ac_logistic_r=float(ac_ext.get("logistic_r", 3.99)),
        ac_chaos_min=float(ac_ext.get("chaos_intensity_min", 0.02)),
        ac_chaos_max=float(ac_ext.get("chaos_intensity_max", 0.25)),
        ac_stagnation_patience=int(ac_ext.get("stagnation_patience", 10)),
        ac_tau_min=float(ac_ext.get("tau_min", 1e-3)),
        ac_tau_max=float(ac_ext.get("tau_max", 10.0)),
    )
    return cfg, raw