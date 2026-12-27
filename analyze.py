# analyze.py
import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.edgecolor": "black",
    "axes.linewidth": 1.0,
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#cccccc",
    "grid.color": "#d8d8d8",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
})

ROOT_DIR = Path(__file__).resolve().parent


def _mpl_version_tuple() -> tuple[int, int]:
    parts = matplotlib.__version__.split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return 3, 8


def resolve_io_paths(results_dir: str | None, config_path: str | None):
    """Xác định thư mục đọc CSV và lưu bảng/ảnh từ --dir hoặc --config."""
    if results_dir:
        out_dir = Path(results_dir)
        if not out_dir.is_absolute():
            out_dir = ROOT_DIR / out_dir
    elif config_path:
        cfg_file = Path(config_path)
        if not cfg_file.is_absolute():
            cfg_file = ROOT_DIR / cfg_file
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        base_out = Path(raw.get("output_dir", "results"))
        if not base_out.is_absolute():
            base_out = ROOT_DIR / base_out
        out_dir = base_out / raw.get("scenario_name", "default")
    else:
        out_dir = ROOT_DIR

    sim_candidates = [
        "simulation_results.csv",
        "simulation_aotpaco_original.csv",
        "simulation_statistics.csv",
    ]
    conv_candidates = [
        "convergence_results.csv",
        "convergence_aotpaco_original.csv",
        "convergence_statistics.csv",
    ]

    sim_path = next((out_dir / p for p in sim_candidates if (out_dir / p).exists()), None)
    conv_path = next((out_dir / p for p in conv_candidates if (out_dir / p).exists()), None)

    if sim_path is None:
        raise FileNotFoundError(
            f"Không tìm thấy CSV kết quả tổng hợp trong '{out_dir}'. "
            "Hãy chạy script thực nghiệm trước hoặc truyền đúng --dir / --config."
        )

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    return sim_path, conv_path, out_dir, fig_dir

def load_plot_settings(config_path: str | None, out_dir: Path) -> dict:
    """Ưu tiên đọc từ --config (để sửa JSON ăn ngay không cần chạy lại mô phỏng),
    nếu chạy bằng --dir thì fallback sang used_config.json trong thư mục kết quả."""
    cfg_file = None
    if config_path:
        p = Path(config_path)
        p = p if p.is_absolute() else (ROOT_DIR / p)
        if p.exists():
            cfg_file = p
    elif (out_dir / "used_config.json").exists():
        cfg_file = out_dir / "used_config.json"

    if cfg_file is None:
        return {}
    raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    return raw.get("experiment", {})


def load_and_filter_data(
    sim_path: Path,
    conv_path: Path | None,
    algorithm: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, str]:
    """Đọc CSV và lọc thuật toán (không hardcode tên thuật toán)."""
    df_sim = pd.read_csv(sim_path)
    df_conv = pd.read_csv(conv_path) if conv_path is not None else None

    label = "Mean ± SD"
    if algorithm:
        if "algorithm" in df_sim.columns:
            df_sim = df_sim[df_sim["algorithm"] == algorithm].copy()
        if df_conv is not None and "algorithm" in df_conv.columns:
            df_conv = df_conv[df_conv["algorithm"] == algorithm].copy()
        label = f"{algorithm} (Mean ± SD)"
    elif "algorithm" in df_sim.columns:
        algos = df_sim["algorithm"].dropna().unique().tolist()
        if len(algos) == 1:
            label = f"{algos[0]} (Mean ± SD)"
        elif len(algos) > 1:
            chosen = algos[0]
            print(
                f"[Cảnh báo] CSV có nhiều thuật toán {algos}. "
                f"Đang chọn '{chosen}'; truyền --algo để lọc cụ thể."
            )
            df_sim = df_sim[df_sim["algorithm"] == chosen].copy()
            if df_conv is not None and "algorithm" in df_conv.columns:
                df_conv = df_conv[df_conv["algorithm"] == chosen].copy()
            label = f"{chosen} (Mean ± SD)"

    if df_sim.empty:
        raise ValueError("Dữ liệu simulation sau khi lọc đang rỗng.")
    return df_sim, df_conv, label


def export_statistical_tables(df_sim: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Tổng hợp thống kê theo số lượng UAV (K) và xuất statistical_summary.csv."""
    grouped = df_sim.groupby("K_uavs", sort=True)
    summary = pd.DataFrame({
        "N_seeds": grouped["seed"].count(),
        "L_cps_mean": grouped["L_cps"].mean(),
        "round_trips_mean": grouped["total_round_trips"].mean(),
        "ave_AoI_mean": grouped["average_AoI"].mean(),
        "ave_AoI_std": grouped["average_AoI"].std().fillna(0.0),
        "ave_AoI_median": grouped["average_AoI"].median(),
        "ave_AoI_min": grouped["average_AoI"].min(),
        "ave_AoI_max": grouped["average_AoI"].max(),
        "peak_AoI_mean": grouped["peak_AoI"].mean(),
        "peak_AoI_std": grouped["peak_AoI"].std().fillna(0.0),
        "peak_AoI_median": grouped["peak_AoI"].median(),
        "peak_AoI_min": grouped["peak_AoI"].min(),
        "peak_AoI_max": grouped["peak_AoI"].max(),
        "flight_time_mean": grouped["total_flight_time"].mean(),
        "upload_time_mean": grouped["total_upload_time"].mean(),
        "offload_time_mean": grouped["total_offload_time"].mean(),
        "exec_time_sec_mean": grouped["execution_time_sec"].mean(),
    }).reset_index().sort_values("K_uavs").reset_index(drop=True)

    total_time = (
        summary["flight_time_mean"]
        + summary["upload_time_mean"]
        + summary["offload_time_mean"]
    )
    summary["total_time_mean"] = total_time
    safe_total = np.where(total_time > 0, total_time, np.nan)
    summary["flight_share_%"] = (summary["flight_time_mean"] / safe_total) * 100.0
    summary["upload_share_%"] = (summary["upload_time_mean"] / safe_total) * 100.0
    summary["offload_share_%"] = (summary["offload_time_mean"] / safe_total) * 100.0

    base_k = int(summary.loc[0, "K_uavs"])
    base_ave = float(summary.loc[0, "ave_AoI_mean"])
    base_peak = float(summary.loc[0, "peak_AoI_mean"])
    summary["ave_AoI_reduction_%"] = (
        ((base_ave - summary["ave_AoI_mean"]) / base_ave) * 100.0 if base_ave > 0 else 0.0
    )
    summary["peak_AoI_reduction_%"] = (
        ((base_peak - summary["peak_AoI_mean"]) / base_peak) * 100.0 if base_peak > 0 else 0.0
    )

    summary_rounded = summary.round(3)
    summary_file = out_dir / "statistical_summary.csv"
    summary_rounded.to_csv(summary_file, index=False, encoding="utf-8")

    print("=" * 96)
    print(f"BẢNG THỐNG KÊ HIỆU NĂNG ({out_dir.resolve().name} | Mốc giảm so với K = {base_k})")
    print("=" * 96)
    display_cols = [
        "K_uavs", "N_seeds", "L_cps_mean", "round_trips_mean",
        "ave_AoI_mean", "ave_AoI_std", "ave_AoI_reduction_%",
        "peak_AoI_mean", "peak_AoI_std", "peak_AoI_reduction_%",
        "total_time_mean", "exec_time_sec_mean",
    ]
    print(summary_rounded[display_cols].to_string(index=False))
    print("=" * 96)
    print(f"-> Đã xuất bảng đầy đủ ra file: {summary_file}\n")
    return summary


def aggregate_convergence(df_conv: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """
    Tổng hợp hội tụ toàn mạng theo từng (K_uavs, run_id, iteration), sau đó lấy trung bình theo seed.
    Ưu tiên trung bình có trọng số theo số SN mỗi UAV phục vụ để khớp chính xác Average AoI toàn mạng.
    """
    weight_candidates = ["uav_sn_count", "num_sns", "sn_count"]
    weight_col = next((c for c in weight_candidates if c in df_conv.columns), None)

    if weight_col is not None:
        df_c = df_conv.copy()
        df_c["_w"] = pd.to_numeric(df_c[weight_col], errors="coerce").fillna(0.0)
        df_c["_w_ave"] = df_c["best_ave_aoi"] * df_c["_w"]
        run_conv = df_c.groupby(["K_uavs", "run_id", "iteration"], as_index=False).agg(
            _w_ave_sum=("_w_ave", "sum"),
            _w_sum=("_w", "sum"),
            best_peak_aoi=("best_peak_aoi", "max"),
        )
        run_conv = run_conv[run_conv["_w_sum"] > 0].copy()
        run_conv["best_ave_aoi"] = run_conv["_w_ave_sum"] / run_conv["_w_sum"]
        run_conv = run_conv[["K_uavs", "run_id", "iteration", "best_ave_aoi", "best_peak_aoi"]]
        used_weighted = True
    else:
        print(
            "[Cảnh báo] convergence_results.csv chưa có cột số SN theo UAV ('uav_sn_count').\n"
            "           Đang dùng trung bình không trọng số theo uav_id — Average AoI khi K >= 2 "
            "sẽ thấp hơn thực tế so với Hình AoI theo K.\n"
            "           Hãy cập nhật cukk_means.py + script chạy thực nghiệm rồi chạy lại."
        )
        run_conv = df_conv.groupby(["K_uavs", "run_id", "iteration"], as_index=False).agg(
            best_ave_aoi=("best_ave_aoi", "mean"),
            best_peak_aoi=("best_peak_aoi", "max"),
        )
        used_weighted = False

    mean_conv = (
        run_conv.groupby(["K_uavs", "iteration"], as_index=False)
        .agg(best_ave_aoi=("best_ave_aoi", "mean"), best_peak_aoi=("best_peak_aoi", "mean"))
        .sort_values(["K_uavs", "iteration"])
        .reset_index(drop=True)
    )
    return mean_conv, used_weighted


def check_convergence_consistency(
    mean_conv: pd.DataFrame,
    summary: pd.DataFrame,
    used_weighted: bool,
) -> None:
    """Đối chiếu giá trị vòng lặp cuối của đường hội tụ với bảng thống kê tổng hợp."""
    last_iter = int(mean_conv["iteration"].max())
    tail = mean_conv[mean_conv["iteration"] == last_iter].set_index("K_uavs")
    print(f"ĐỐI CHIẾU VÒNG LẶP CUỐI (t = {last_iter}) VS. BẢNG THỐNG KÊ "
          f"({'có trọng số SN' if used_weighted else 'chưa có trọng số SN'}):")
    print(f"  {'K':>2} | {'Avg(Sim)':>9} {'Avg(Conv)':>9} {'Lệch':>8} | "
          f"{'Peak(Sim)':>9} {'Peak(Conv)':>10} {'Lệch':>8}")
    print("  " + "-" * 70)
    for _, row in summary.iterrows():
        k = int(row["K_uavs"])
        if k not in tail.index:
            continue
        a_sim = float(row["ave_AoI_mean"])
        a_conv = float(tail.loc[k, "best_ave_aoi"])
        p_sim = float(row["peak_AoI_mean"])
        p_conv = float(tail.loc[k, "best_peak_aoi"])
        print(
            f"  {k:>2} | {a_sim:>9.3f} {a_conv:>9.3f} {a_conv - a_sim:>+8.3f} | "
            f"{p_sim:>9.3f} {p_conv:>10.3f} {p_conv - p_sim:>+8.3f}"
        )

    bump_notes = []
    for k, grp in mean_conv.groupby("K_uavs"):
        grp_s = grp.sort_values("iteration")
        d_ave = np.diff(grp_s["best_ave_aoi"].values)
        d_peak = np.diff(grp_s["best_peak_aoi"].values)
        if np.any(d_ave > 1e-3):
            bump_notes.append(f"K={int(k)} (Avg +{d_ave.max():.2f}s)")
        if np.any(d_peak > 1e-3):
            bump_notes.append(f"K={int(k)} (Peak +{d_peak.max():.2f}s)")
    if bump_notes:
        print(
            "  [Lưu ý] Có bước tăng nhẹ trên đường hội tụ ở: "
            + ", ".join(bump_notes)
            + " (bình thường vì chọn nghiệm thỏa hiệp tổng ave_aoi + peak_aoi)."
        )
    print()


def _detect_zoom_end(mean_conv: pd.DataFrame, tol_rel: float = 0.005) -> int:
    """Tự xác định mốc vòng lặp mà mọi đường cong đã nằm trong ±tol_rel quanh giá trị cuối."""
    max_iter = int(mean_conv["iteration"].max())
    latest_settle = 10
    for _, grp in mean_conv.groupby("K_uavs"):
        grp_s = grp.sort_values("iteration")
        iters = grp_s["iteration"].values
        for col in ("best_ave_aoi", "best_peak_aoi"):
            vals = grp_s[col].values
            final_v = max(abs(float(vals[-1])), 1e-9)
            rel_err = np.abs(vals - vals[-1]) / final_v
            outside = np.where(rel_err > tol_rel)[0]
            if len(outside) > 0:
                settle_it = int(iters[min(outside[-1] + 1, len(iters) - 1)])
                latest_settle = max(latest_settle, settle_it)
    padded = int(np.ceil((latest_settle * 1.35) / 5.0) * 5)
    return min(max_iter, max(20, padded))


def plot_fig1_aoi_vs_uav(summary: pd.DataFrame, fig_dir: Path, legend_label: str) -> Path:
    """Hình 1: Average AoI và Peak AoI theo số lượng UAV (K), nhãn đặt trên đỉnh thanh SD."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    k_vals = summary["K_uavs"].values

    specs = [
        (
            axes[0], "ave_AoI_mean", "ave_AoI_std", "-o", "#d95f02",
            "(a) Average AoI theo số lượng UAV", "Average AoI (s)",
        ),
        (
            axes[1], "peak_AoI_mean", "peak_AoI_std", "-s", "#1b9e77",
            "(b) Peak AoI theo số lượng UAV", "Peak AoI (s)",
        ),
    ]

    for ax, col_m, col_s, fmt, color, title, ylabel in specs:
        means = summary[col_m].values
        stds = summary[col_s].fillna(0.0).values
        ax.errorbar(
            k_vals, means, yerr=stds,
            fmt=fmt, color=color, ecolor=color, elinewidth=1.5,
            capsize=4.5, capthick=1.5, linewidth=2.2, markersize=7,
            label=legend_label, zorder=3,
        )
        ax.fill_between(k_vals, means - stds, means + stds, color=color, alpha=0.13, zorder=1)

        for x, m, s in zip(k_vals, means, stds):
            ax.annotate(
                f"{m:.1f}s",
                xy=(x, m + s),
                xytext=(0, 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9.2,
                fontweight="bold",
                color="#1f1f1f",
            )

        y_lo = float(np.min(means - stds))
        y_hi = float(np.max(means + stds))
        span = max(y_hi - y_lo, 10.0)
        ax.set_ylim(max(0.0, y_lo - span * 0.10), y_hi + span * 0.22)
        ax.set_xticks(k_vals)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Số lượng UAV (K)")
        ax.set_ylabel(ylabel)
        ax.grid(True)
        ax.legend(loc="upper right", fontsize=9.2, framealpha=0.95)

    fig.tight_layout(w_pad=2.4)
    out_file = fig_dir / "fig1_aoi_vs_k.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"-> Đã lưu biểu đồ: {out_file}")
    return out_file


def plot_fig2_convergence(
    mean_conv: pd.DataFrame,
    fig_dir: Path,
    zoom_iter: int | None = None,
    enable_zoom: bool = True,
) -> Path:
    """Hình 2: Đường cong hội tụ với legend chung ngoài khung và vùng phóng to giai đoạn đầu."""
    k_list = sorted(mean_conv["K_uavs"].unique())
    max_iter = int(mean_conv["iteration"].max())
    min_iter = int(mean_conv["iteration"].min())

    if enable_zoom:
        z_end = int(zoom_iter) if zoom_iter is not None else _detect_zoom_end(mean_conv)
        z_end = min(max_iter, max(min_iter + 5, z_end))
        show_zoom = (zoom_iter is not None and z_end < max_iter) or (z_end <= int(0.65 * max_iter))
    else:
        z_end = max_iter
        show_zoom = False

    n_rows = 2 if show_zoom else 1
    fig_h = 8.8 if show_zoom else 5.5
    fig, axes = plt.subplots(n_rows, 2, figsize=(13.2, fig_h), squeeze=False)

    cmap = plt.get_cmap("tab10")
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    mark_step_full = max(1, (max_iter - min_iter + 1) // 10)
    mark_step_zoom = max(1, (z_end - min_iter + 1) // 8)

    handles = []
    labels = []

    for idx, k in enumerate(k_list):
        sub = mean_conv[mean_conv["K_uavs"] == k].sort_values("iteration")
        c = cmap(idx % 10)
        m = markers[idx % len(markers)]
        lbl = f"K = {int(k)} UAV"

        line_a, = axes[0, 0].plot(
            sub["iteration"], sub["best_ave_aoi"],
            color=c, marker=m, markevery=mark_step_full,
            markersize=5.2, linewidth=2.0, label=lbl,
        )
        axes[0, 1].plot(
            sub["iteration"], sub["best_peak_aoi"],
            color=c, marker=m, markevery=mark_step_full,
            markersize=5.2, linewidth=2.0, label=lbl,
        )
        handles.append(line_a)
        labels.append(lbl)

        if show_zoom:
            sub_z = sub[sub["iteration"] <= z_end]
            axes[1, 0].plot(
                sub_z["iteration"], sub_z["best_ave_aoi"],
                color=c, marker=m, markevery=mark_step_zoom,
                markersize=5.2, linewidth=2.0,
            )
            axes[1, 1].plot(
                sub_z["iteration"], sub_z["best_peak_aoi"],
                color=c, marker=m, markevery=mark_step_zoom,
                markersize=5.2, linewidth=2.0,
            )

    top_specs = [
        (axes[0, 0], "(a) Hội tụ Average AoI (nghiệm tốt nhất)", "Average AoI (s)"),
        (axes[0, 1], "(b) Hội tụ Peak AoI (nghiệm tốt nhất)", "Peak AoI (s)"),
    ]
    for ax, title, ylabel in top_specs:
        if show_zoom:
            ax.axvspan(min_iter, z_end, color="#ffd92f", alpha=0.14, zorder=0)
        ax.set_title(title, pad=10)
        ax.set_xlabel("Vòng lặp (t)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(min_iter, max_iter)
        ax.grid(True)

    if show_zoom:
        bot_specs = [
            (axes[1, 0], f"(c) Phóng to giai đoạn đầu (t = {min_iter}–{z_end})", "Average AoI (s)"),
            (axes[1, 1], f"(d) Phóng to giai đoạn đầu (t = {min_iter}–{z_end})", "Peak AoI (s)"),
        ]
        for ax, title, ylabel in bot_specs:
            ax.set_title(title, pad=10)
            ax.set_xlabel("Vòng lặp (t)")
            ax.set_ylabel(ylabel)
            ax.set_xlim(min_iter, z_end)
            ax.grid(True)

    ncol = min(len(handles), 5)
    fig.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=ncol,
        fontsize=9.5,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
    )

    rect_top = 0.925 if show_zoom else 0.885
    fig.tight_layout(rect=[0.0, 0.0, 1.0, rect_top], w_pad=2.4, h_pad=2.4)
    out_file = fig_dir / "fig2_convergence.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"-> Đã lưu biểu đồ: {out_file}"
          + (f" (có khung phóng to t = {min_iter}–{z_end})" if show_zoom else ""))
    return out_file


def plot_fig3_distribution_and_time(
    df_sim: pd.DataFrame,
    summary: pd.DataFrame,
    fig_dir: Path,
) -> Path:
    """Hình 3: Boxplot phân phối Average AoI (có chú giải đầy đủ) và phân rã thời gian hệ thống."""
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.6))
    k_vals = sorted(df_sim["K_uavs"].unique())

    data_groups = [df_sim[df_sim["K_uavs"] == k]["average_AoI"].values for k in k_vals]
    tick_kw = (
        {"tick_labels": [str(int(k)) for k in k_vals]}
        if _mpl_version_tuple() >= (3, 9)
        else {"labels": [str(int(k)) for k in k_vals]}
    )

    bp = axes[0].boxplot(
        data_groups,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(marker="D", markeredgecolor="black", markerfacecolor="#d95f02", markersize=6.2),
        medianprops=dict(color="black", linewidth=1.8),
        flierprops=dict(marker="o", markerfacecolor="white", markeredgecolor="#333333",
                        markersize=5.8, markeredgewidth=1.0),
        **tick_kw,
    )
    for patch in bp["boxes"]:
        patch.set_facecolor("#a6cee3")
        patch.set_edgecolor("black")
        patch.set_alpha(0.88)

    all_vals = np.concatenate(data_groups)
    y_lo, y_hi = float(np.min(all_vals)), float(np.max(all_vals))
    span = max(y_hi - y_lo, 10.0)
    axes[0].set_ylim(max(0.0, y_lo - span * 0.08), y_hi + span * 0.16)

    box_handles = [
        Line2D([0], [0], color="black", lw=1.8, label="Trung vị (Median)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="#d95f02",
               markeredgecolor="black", markersize=6.5, label="Trung bình (Mean)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
               markeredgecolor="#333333", markeredgewidth=1.0, markersize=6.0,
               label="Ngoại lai (Outlier)"),
    ]
    axes[0].legend(handles=box_handles, loc="upper right", fontsize=8.8, framealpha=0.95)
    axes[0].set_title("(a) Phân phối Average AoI qua các seed", pad=10)
    axes[0].set_xlabel("Số lượng UAV (K)")
    axes[0].set_ylabel("Average AoI (s)")
    axes[0].grid(True, axis="y")

    x = np.arange(len(k_vals))
    width = 0.54
    flight = summary["flight_time_mean"].values
    upload = summary["upload_time_mean"].values
    offload = summary["offload_time_mean"].values
    totals = flight + upload + offload

    axes[1].bar(x, flight, width, label="Thời gian bay", color="#377eb8",
                edgecolor="black", linewidth=0.9)
    axes[1].bar(x, upload, width, bottom=flight, label="Tải lên từ SN",
                color="#ff7f00", edgecolor="black", linewidth=0.9)
    axes[1].bar(x, offload, width, bottom=flight + upload, label=r"Xả về $v_0$",
                color="#4daf4a", edgecolor="black", linewidth=0.9)

    max_tot = float(np.max(totals)) if len(totals) > 0 else 100.0
    axes[1].set_ylim(0.0, max_tot * 1.25)

    for xi, tot in zip(x, totals):
        axes[1].text(
            xi, tot + max_tot * 0.02,
            f"{tot:.1f}s",
            ha="center", va="bottom",
            fontsize=8.8, fontweight="bold", color="#1f1f1f",
        )

    axes[1].set_title("(b) Phân rã tổng thời gian tích lũy toàn đội UAV", pad=10)
    axes[1].set_xlabel("Số lượng UAV (K)")
    axes[1].set_ylabel("Tổng thời gian tích lũy (s)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([str(int(k)) for k in k_vals])
    axes[1].grid(True, axis="y")
    axes[1].legend(
        loc="upper center",
        ncol=3,
        fontsize=8.8,
        columnspacing=1.1,
        handletextpad=0.5,
        framealpha=0.95,
    )

    fig.tight_layout(w_pad=2.4)
    out_file = fig_dir / "fig3_distribution_and_time.png"
    fig.savefig(out_file, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"-> Đã lưu biểu đồ: {out_file}")
    return out_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Thống kê và vẽ biểu đồ cho kết quả mô phỏng multi-UAV AoI."
    )
    parser.add_argument("--dir", dest="results_dir", default=None,
                        help="Thư mục chứa CSV kết quả (vd: results/clustered_heterogeneous_v1).")
    parser.add_argument("--config", default=None,
                        help="Đường dẫn JSON để tự suy ra thư mục results/<scenario_name>.")
    parser.add_argument("--algo", default=None,
                        help="Tên thuật toán cần lọc nếu CSV có cột 'algorithm'.")
    parser.add_argument("--label", default=None,
                        help="Nhãn tùy chỉnh cho đường biểu diễn trên Hình 1.")
    parser.add_argument("--zoom-iter", type=int, default=None,
                        help="Ghi đè mốc vòng lặp kết thúc của khung phóng to trên Hình 2.")
    zoom_group = parser.add_mutually_exclusive_group()
    zoom_group.add_argument(
        "--zoom", action="store_true",
        help="Ép vẽ thêm 2 khung phóng to (c), (d) (ghi đè config.json).",
    )
    zoom_group.add_argument(
        "--no-zoom", action="store_true",
        help="Ép chỉ vẽ (a), (b) (ghi đè config.json).",
    )
    args = parser.parse_args()

    default_cfg = args.config
    if args.results_dir is None and default_cfg is None:
        for rel in ("configs/config.json", "configs/experiment_config.json"):
            candidate = ROOT_DIR / rel
            if candidate.exists():
                default_cfg = str(candidate)
                break

    sim_file, conv_file, out_dir, fig_dir = resolve_io_paths(args.results_dir, default_cfg)
    print(f"Đang đọc dữ liệu từ:\n  - {sim_file}\n  - {conv_file or '(không có file hội tụ)'}\n")

    df_sim, df_conv, auto_label = load_and_filter_data(sim_file, conv_file, algorithm=args.algo)
    legend_lbl = args.label if args.label else auto_label

    summary_df = export_statistical_tables(df_sim, out_dir)
    plot_fig1_aoi_vs_uav(summary_df, fig_dir, legend_label=legend_lbl)

    if df_conv is not None and not df_conv.empty:
        plot_cfg = load_plot_settings(default_cfg, out_dir)
        if args.no_zoom:
            enable_zoom = False
        elif args.zoom:
            enable_zoom = True
        else:
            enable_zoom = bool(plot_cfg.get("show_convergence_zoom", False))

        mean_conv_df, used_w = aggregate_convergence(df_conv)
        check_convergence_consistency(mean_conv_df, summary_df, used_w)
        plot_fig2_convergence(
            mean_conv_df, fig_dir,
            zoom_iter=args.zoom_iter,
            enable_zoom=enable_zoom,
        )
    else:
        print("[Lưu ý] Bỏ qua biểu đồ hội tụ vì chưa có dữ liệu convergence_results.csv.")

    plot_fig3_distribution_and_time(df_sim, summary_df, fig_dir)
    print("\nHoàn tất toàn bộ thống kê và xuất biểu đồ!")