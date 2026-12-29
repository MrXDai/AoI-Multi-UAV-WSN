# run.py
import argparse
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from src.channel_aoi import ChannelAndAoIModel
from src.clustering.cukk_means import CUKKMeansPlanner
from src.clustering.scadc import SCADCClustering
from src.config import load_experiment_config
from src.solvers.aotpaco import AOTPACOSolver
from src.solvers.ac_aotpaco import ACAOTPACOSolver
from src.topology import (
    format_topology_title,
    generate_sensor_nodes,
    plot_sensor_topology,
    sample_sensor_channel_params,
)

ROOT_DIR = Path(__file__).resolve().parent


def _resolve_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (ROOT_DIR / p)


def _resolve_default_config() -> Path:
    """Ưu tiên configs/config.json, fallback sang configs/experiment_config.json."""
    for rel in ("configs/config.json", "configs/experiment_config.json"):
        candidate = ROOT_DIR / rel
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Không tìm thấy configs/config.json hoặc configs/experiment_config.json. "
        "Hãy truyền đường dẫn bằng --config."
    )

def _build_solver(cfg, channel_model: ChannelAndAoIModel):
    """Khởi tạo solver theo cfg.solver_type (mặc định AOTPACO)."""
    solver_name = str(getattr(cfg, "solver_type", "AOTPACO")).strip().upper()
    if solver_name == "AOTPACO":
        return AOTPACOSolver(cfg, channel_model)
    if solver_name in ("AC_AOTPACO", "AC-AOTPACO", "ACAOTPACO"):
        return ACAOTPACOSolver(cfg, channel_model)
    raise ValueError(
        f"solver_type không được hỗ trợ: '{solver_name}'. "
        "Hiện hỗ trợ: 'AOTPACO', 'AC_AOTPACO'."
    )

def _get_uav_sn_count(uav_sn_counts, uav_id: int) -> int:
    if not uav_sn_counts:
        return 0
    if isinstance(uav_sn_counts, dict):
        if uav_id in uav_sn_counts:
            return int(uav_sn_counts[uav_id])
        return int(uav_sn_counts.get(str(uav_id), 0))
    if isinstance(uav_sn_counts, (list, tuple, np.ndarray)) and 0 <= uav_id < len(uav_sn_counts):
        return int(uav_sn_counts[uav_id])
    return 0


def _extract_convergence_rows(
    run_id: int,
    seed: int,
    k_val: int,
    uav_convergence_logs,
    uav_sn_counts=None,
    algorithm: str | None = None,
) -> list[dict]:
    """Chuyển uav_convergence_logs thành danh sách dòng CSV kèm trọng số uav_sn_count."""
    rows: list[dict] = []
    if not uav_convergence_logs:
        return rows

    items = (
        uav_convergence_logs.items()
        if isinstance(uav_convergence_logs, dict)
        else enumerate(uav_convergence_logs)
    )
    for uav_id, logs in items:
        if not logs:
            continue
        uid = int(uav_id)
        sn_count = _get_uav_sn_count(uav_sn_counts, uid)
        for entry in logs:
            rows.append({
                "run_id": run_id,
                "seed": seed,
                "K_uavs": k_val,
                "algorithm": algorithm,
                "uav_id": uid,
                "uav_sn_count": sn_count,
                "iteration": int(entry["iteration"]),
                "best_path_value": round(float(entry["best_path_value"]), 4),
                "best_ave_aoi": round(float(entry["best_ave_aoi"]), 4),
                "best_peak_aoi": round(float(entry["best_peak_aoi"]), 4),
                "pareto_size": int(entry["pareto_size"]),
            })
    return rows


def run_single_experiment(task_args: tuple) -> dict:
    """Chạy độc lập 1 kịch bản (K, seed) trên một worker process."""
    (
        cfg_path_str,
        run_id,
        seed_val,
        k_val,
        capture_topology,
    ) = task_args

    t_start = time.perf_counter()
    cfg, raw = load_experiment_config(cfg_path_str, fixed_K=k_val)
    env_cfg = raw["environment"]
    ch_cfg = raw["sensor_and_channel"]

    rng = np.random.default_rng(seed_val)
    sn_spacetime = generate_sensor_nodes(env_cfg, rng)
    sensor_params = sample_sensor_channel_params(ch_cfg, cfg.M, rng)

    channel_model = ChannelAndAoIModel(cfg)
    channel_model.set_sensor_channel_params(sensor_params)

    # Bước 1: Phân cụm không gian-thời gian SCADC -> tìm các CP
    scadc = SCADCClustering(cfg, channel_model)
    scadc_res = scadc.run(sn_spacetime)

    L_cps = int(scadc_res["L"])
    cp_coords_2d = scadc_res["cp_coords_2d"]
    cp_to_sns = scadc_res["cp_to_sns"]
    zeta_sn_cp = scadc_res["zeta_sn_cp"]

    # Bước 2 & 3: Phân cụm CUKK-Means và tối ưu quỹ đạo bằng AOTPACO/AC-AOTPACO
    algo_name = str(cfg.solver_type).upper()
    aco_solver = _build_solver(cfg, channel_model)
    planner = CUKKMeansPlanner(cfg, channel_model, aco_solver)
    plan_res = planner.run(cp_coords_2d, cp_to_sns, zeta_sn_cp, cfg.M, rng)

    K_actual = int(plan_res["K"])
    trip_counts = plan_res["uav_round_trips_count"]
    total_round_trips = (
        int(sum(trip_counts.values()))
        if isinstance(trip_counts, dict)
        else int(np.sum(trip_counts))
    )
    eval_summary = plan_res["eval_summary"]
    exec_time = round(time.perf_counter() - t_start, 3)

    summary_row = {
        "run_id": run_id,
        "seed": seed_val,
        "M_sensors": int(cfg.M),
        "L_cps": L_cps,
        "K_uavs": K_actual,
        "total_round_trips": total_round_trips,
        "T_max": float(cfg.T_max),
        "eps_spatial": float(cfg.eps_spatial),
        "eps_temporal": float(cfg.eps_temporal),
        "theta_penalty": float(cfg.theta_penalty),
        "aco_ants": int(cfg.num_ants),
        "aco_iterations": int(cfg.aco_max_iter),
        "average_AoI": round(float(eval_summary["ave_aoi"]), 4),
        "peak_AoI": round(float(eval_summary["peak_aoi"]), 4),
        "total_flight_time": round(float(eval_summary["total_flight_time"]), 4),
        "total_upload_time": round(float(eval_summary["total_upload_time"]), 4),
        "total_offload_time": round(float(eval_summary["total_offload_time"]), 4),
        "max_trip_time": round(float(eval_summary["max_trip_time"]), 4),
        "execution_time_sec": exec_time,
        # Metadata phục vụ đối sánh nhiều kịch bản JSON khác nhau
        "scenario_name": raw.get("scenario_name", "default"),
        "algorithm": algo_name,
        "distribution": env_cfg.get("distribution", {}).get("type", "uniform"),
        "area_width": float(env_cfg["area_width"]),
        "area_height": float(env_cfg["area_height"]),
        "P_u_mean": round(float(np.mean(sensor_params["P_u"])), 5),
        "noise_dbm_mean": round(float(np.mean(sensor_params["noise_power_dbm"])), 3),
        "env_a_mean": round(float(np.mean(sensor_params["env_a"])), 3),
        "delta_nlos_db_mean": round(float(np.mean(sensor_params["delta_nlos_db"])), 3),
    }

    uav_sn_counts = plan_res.get("uav_sn_counts")
    conv_rows = _extract_convergence_rows(
        run_id=run_id,
        seed=seed_val,
        k_val=K_actual,
        uav_convergence_logs=plan_res.get("uav_convergence_logs"),
        uav_sn_counts=uav_sn_counts,
        algorithm=algo_name,
    )

    result = {
        "summary_row": summary_row,
        "conv_rows": conv_rows,
        "has_uav_sn_counts": uav_sn_counts is not None,
        "topology_payload": None,
    }
    if capture_topology:
        result["topology_payload"] = {
            "seed": seed_val,
            "sn_spacetime": sn_spacetime,
            "data_center_pos": cfg.data_center_pos,
            "area_width": float(env_cfg["area_width"]),
            "area_height": float(env_cfg["area_height"]),
            "sensor_params": sensor_params,
            "cp_coords_2d": cp_coords_2d,
            "cp_to_sns": cp_to_sns,
        }
    return result


def run_batch_and_export_csv(config_path: str | Path) -> None:
    cfg_path = _resolve_path(config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình: {cfg_path}")

    _, raw = load_experiment_config(cfg_path)
    exp_cfg = raw["experiment"]
    env_cfg = raw["environment"]

    scenario_name = raw.get("scenario_name", "default")
    out_dir = _resolve_path(raw.get("output_dir", "results")) / scenario_name
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_path, out_dir / "used_config.json")

    uav_counts = [int(k) for k in exp_cfg["uav_counts"]]
    num_seeds = int(exp_cfg["num_seeds"])
    base_seed = int(exp_cfg["base_seed"])
    save_topo = bool(exp_cfg.get("save_topology_plot", True))
    topo_idx = int(exp_cfg.get("topology_seed_index", 0))
    show_cps = bool(exp_cfg.get("show_cps_on_map", True))

    tasks: list[tuple] = []
    run_id = 1
    for k_val in uav_counts:
        for s_idx in range(num_seeds):
            seed_val = base_seed + s_idx
            capture_topo = save_topo and (k_val == uav_counts[0]) and (s_idx == topo_idx)
            tasks.append((str(cfg_path), run_id, seed_val, k_val, capture_topo))
            run_id += 1

    cfg_workers = exp_cfg.get("max_workers")
    max_workers = (
        max(1, int(cfg_workers))
        if cfg_workers is not None
        else max(1, (os.cpu_count() or 2) - 1)
    )
    max_workers = min(max_workers, len(tasks))

    print("=" * 72)
    print(f"BẮT ĐẦU THỰC NGHIỆM: {scenario_name}")
    print(f"  - File cấu hình : {cfg_path}")
    print(f"  - Solver        : {str(raw.get('solver_type', 'AOTPACO')).upper()}")
    print(f"  - Phân phối SN  : {env_cfg['distribution']['type']} (M = {env_cfg['M']})")
    print(f"  - Khu vực       : {env_cfg['area_width']}m x {env_cfg['area_height']}m")
    print(f"  - K UAV         : {uav_counts} | Số seed: {num_seeds} | Tổng lượt: {len(tasks)}")
    print(f"  - Số tiến trình : {max_workers}")
    print(f"  - Thư mục xuất  : {out_dir}")
    print("=" * 72)

    t_all = time.perf_counter()
    summary_rows: list[dict] = []
    conv_rows: list[dict] = []
    missing_sn_counts = False
    topo_payload = None
    completed = 0

    if max_workers == 1:
        for task in tasks:
            res = run_single_experiment(task)
            summary_rows.append(res["summary_row"])
            conv_rows.extend(res["conv_rows"])
            missing_sn_counts = missing_sn_counts or (not res["has_uav_sn_counts"])
            if res["topology_payload"] is not None:
                topo_payload = res["topology_payload"]
            completed += 1
            if completed % 10 == 0 or completed == len(tasks):
                print(f"  -> Tiến độ: {completed}/{len(tasks)} lượt hoàn tất")
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(run_single_experiment, t) for t in tasks]
            for fut in as_completed(futures):
                res = fut.result()
                summary_rows.append(res["summary_row"])
                conv_rows.extend(res["conv_rows"])
                missing_sn_counts = missing_sn_counts or (not res["has_uav_sn_counts"])
                if res["topology_payload"] is not None:
                    topo_payload = res["topology_payload"]
                completed += 1
                if completed % 10 == 0 or completed == len(tasks):
                    print(f"  -> Tiến độ: {completed}/{len(tasks)} lượt hoàn tất")

    # Sắp xếp lại đúng theo run_id để CSV gọn gàng, tái lập được
    df_sim = pd.DataFrame(summary_rows).sort_values("run_id").reset_index(drop=True)
    sim_csv = out_dir / "simulation_results.csv"
    df_sim.to_csv(sim_csv, index=False, encoding="utf-8")

    conv_csv = out_dir / "convergence_results.csv"
    if conv_rows:
        df_conv = (
            pd.DataFrame(conv_rows)
            .sort_values(["run_id", "uav_id", "iteration"])
            .reset_index(drop=True)
        )
        if missing_sn_counts or (df_conv["uav_sn_count"].sum() == 0):
            print(
                "[Cảnh báo] Chưa nhận được 'uav_sn_counts' hợp lệ từ CUKKMeansPlanner.run(). "
                "Đã bỏ qua cột uav_sn_count — hãy cập nhật src/clustering/cukk_means.py rồi chạy lại!"
            )
            df_conv = df_conv.drop(columns=["uav_sn_count"])
        df_conv.to_csv(conv_csv, index=False, encoding="utf-8")
    elif conv_csv.exists():
        # Tránh giữ lại file hội tụ cũ khi lượt chạy mới không xuất log hội tụ
        conv_csv.unlink()

    # Vẽ sơ đồ vị trí sensor, v_0 và cụm SCADC ở tiến trình chính (tránh xung đột GUI Windows)
    if topo_payload is not None:
        topo_file = fig_dir / f"topology_seed{topo_payload['seed']}.png"
        plot_sensor_topology(
            sn_spacetime=topo_payload["sn_spacetime"],
            data_center_pos=topo_payload["data_center_pos"],
            area_width=topo_payload["area_width"],
            area_height=topo_payload["area_height"],
            sensor_params=topo_payload["sensor_params"],
            cp_coords_2d=topo_payload["cp_coords_2d"] if show_cps else None,
            cp_to_sns=topo_payload["cp_to_sns"] if show_cps else None,
            title_prefix=format_topology_title(
                env_cfg["distribution"]["type"],
                topo_payload["seed"],
            ),
            save_path=topo_file,
        )
        print(f"  -> Đã xuất sơ đồ topology: {topo_file}")

    elapsed = time.perf_counter() - t_all
    print("=" * 72)
    print(f"HOÀN TẤT TRONG {elapsed:.2f} giây!")
    print(f"  - CSV tổng hợp : {sim_csv}")
    print(f"  - CSV hội tụ   : {conv_csv if conv_rows else '(không có log hội tụ)'}")
    print(f"  - Chạy bước vẽ biểu đồ bằng: python analyze.py --config {cfg_path}")
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chạy thực nghiệm AoI Multi-UAV từ file cấu hình JSON."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Đường dẫn file JSON cấu hình (mặc định: configs/config.json hoặc configs/experiment_config.json).",
    )
    args = parser.parse_args()
    cfg_arg = args.config if args.config else _resolve_default_config()
    run_batch_and_export_csv(cfg_arg)