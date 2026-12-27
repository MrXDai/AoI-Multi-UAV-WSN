# src/topology.py
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable

DIST_LABELS_VI = {
    "uniform": "Phân bố đều",
    "gaussian": "Phân bố chuẩn",
    "normal": "Phân bố chuẩn",
    "clustered": "Phân bố theo cụm",
    "hotspot": "Phân bố điểm nóng",
    "ring": "Phân bố hình vành khuyên",
    "grid_jitter": "Phân bố lưới nhiễu",
}


def format_topology_title(dist_type: str, seed: int | None = None) -> str:
    """Tạo tiêu đề tiếng Việt đồng nhất cho sơ đồ bố trí sensor."""
    label = DIST_LABELS_VI.get(dist_type.lower(), dist_type)
    if seed is not None:
        return f"{label} (seed = {seed})"
    return label


def resolve_point(spec, width: float, height: float) -> np.ndarray:
    """Chuyển 'center' hoặc tọa độ [x, y] / [x, y, z] thành mảng 3D."""
    if isinstance(spec, str) and spec.lower() == "center":
        return np.array([width / 2.0, height / 2.0, 0.0], dtype=float)
    arr = np.asarray(spec, dtype=float)
    if arr.size == 2:
        return np.array([arr[0], arr[1], 0.0], dtype=float)
    if arr.size == 3:
        return arr.copy()
    raise ValueError(f"Tọa độ không hợp lệ: {spec}")


def sample_param(spec, rng: np.random.Generator, size: int | None = None,
                 mode: str = "per_sensor"):
    """Nhận 1 số cố định (vd: 0.1) hoặc miền [min, max] (vd: [0.05, 0.2])."""
    if isinstance(spec, (int, float)):
        val = float(spec)
        return np.full(size, val, dtype=float) if size is not None else val
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        low, high = float(spec[0]), float(spec[1])
        if low > high:
            raise ValueError(f"Miền giá trị không hợp lệ: [{low}, {high}]")
        if size is None or mode == "per_scenario":
            draw = float(rng.uniform(low, high))
            return np.full(size, draw, dtype=float) if size is not None else draw
        return rng.uniform(low, high, size=size)
    raise ValueError(f"Tham số '{spec}' phải là 1 số hoặc mảng [min, max].")


def generate_sensor_nodes(env_cfg: dict, rng: np.random.Generator) -> np.ndarray:
    """Sinh tọa độ không gian-thời gian (x, y, z_time) cho M sensor theo cấu hình JSON."""
    M = int(env_cfg["M"])
    W = float(env_cfg["area_width"])
    H = float(env_cfg["area_height"])
    dist_cfg = env_cfg.get("distribution", {"type": "uniform"})
    dist_type = dist_cfg.get("type", "uniform").lower()

    if dist_type == "uniform":
        xy = np.column_stack([rng.uniform(0.0, W, M), rng.uniform(0.0, H, M)])

    elif dist_type in ("gaussian", "normal"):
        mean_pt = resolve_point(dist_cfg.get("gaussian_mean", "center"), W, H)[:2]
        std = dist_cfg.get("gaussian_std", min(W, H) * 0.2)
        if isinstance(std, (int, float)):
            std_x = std_y = float(std)
        else:
            std_x, std_y = float(std[0]), float(std[1])
        x = np.clip(rng.normal(mean_pt[0], std_x, M), 0.0, W)
        y = np.clip(rng.normal(mean_pt[1], std_y, M), 0.0, H)
        xy = np.column_stack([x, y])

    elif dist_type in ("clustered", "hotspot"):
        noise_ratio = float(dist_cfg.get("noise_ratio", 0.0))
        n_noise = int(round(M * np.clip(noise_ratio, 0.0, 1.0)))
        n_clustered = M - n_noise
        centers_raw = dist_cfg.get("centers")
        if centers_raw:
            centers = np.asarray(centers_raw, dtype=float)
            n_clusters = len(centers)
        else:
            n_clusters = max(1, int(dist_cfg.get("num_clusters", 4)))
            margin_x, margin_y = W * 0.15, H * 0.15
            centers = np.column_stack([
                rng.uniform(margin_x, W - margin_x, n_clusters),
                rng.uniform(margin_y, H - margin_y, n_clusters)
            ])
        cluster_std = float(dist_cfg.get("cluster_std", min(W, H) * 0.08))
        assign = rng.integers(0, n_clusters, size=n_clustered)
        pts_c = centers[assign] + rng.normal(0.0, cluster_std, size=(n_clustered, 2))
        pts_c[:, 0] = np.clip(pts_c[:, 0], 0.0, W)
        pts_c[:, 1] = np.clip(pts_c[:, 1], 0.0, H)
        if n_noise > 0:
            pts_n = np.column_stack([
                rng.uniform(0.0, W, n_noise),
                rng.uniform(0.0, H, n_noise)
            ])
            xy = np.vstack([pts_c, pts_n])
            rng.shuffle(xy)
        else:
            xy = pts_c

    elif dist_type == "ring":
        center = resolve_point(dist_cfg.get("ring_center", "center"), W, H)[:2]
        r_in = float(dist_cfg.get("ring_inner_radius", min(W, H) * 0.25))
        r_out = float(dist_cfg.get("ring_outer_radius", min(W, H) * 0.45))
        angles = rng.uniform(0.0, 2.0 * np.pi, M)
        radii = np.sqrt(rng.uniform(r_in ** 2, r_out ** 2, M))
        x = np.clip(center[0] + radii * np.cos(angles), 0.0, W)
        y = np.clip(center[1] + radii * np.sin(angles), 0.0, H)
        xy = np.column_stack([x, y])

    elif dist_type == "grid_jitter":
        cols = int(np.ceil(np.sqrt(M * W / H)))
        rows = int(np.ceil(M / cols))
        xs = np.linspace(W * 0.08, W * 0.92, cols)
        ys = np.linspace(H * 0.08, H * 0.92, rows)
        gx, gy = np.meshgrid(xs, ys)
        base = np.column_stack([gx.ravel(), gy.ravel()])[:M]
        jitter = float(dist_cfg.get("jitter_std", min(W / cols, H / rows) * 0.15))
        xy = base + rng.normal(0.0, jitter, size=base.shape)
        xy[:, 0] = np.clip(xy[:, 0], 0.0, W)
        xy[:, 1] = np.clip(xy[:, 1], 0.0, H)

    else:
        raise ValueError(
            f"Không hỗ trợ kiểu phân phối '{dist_type}'. "
            "Chọn một trong: uniform, gaussian, clustered, ring, grid_jitter."
        )

    z_min, z_max = env_cfg.get("z_time_range", [0.0, 60.0])
    z_time = rng.uniform(float(z_min), float(z_max), size=(M, 1))
    return np.hstack([xy, z_time])


def sample_sensor_channel_params(ch_cfg: dict, M: int,
                                 rng: np.random.Generator) -> dict:
    """Sinh công suất phát sensor và các tham số kênh truyền theo miền JSON."""
    mode = ch_cfg.get("random_mode", "per_sensor")
    keys = [
        "P_u", "noise_power_dbm", "env_a", "env_b",
        "delta_los_db", "delta_nlos_db", "beta_db",
        "bandwidth", "carrier_freq", "data_size_bits"
    ]
    params = {k: sample_param(ch_cfg[k], rng, size=M, mode=mode) for k in keys}
    params["delta_nlos_db"] = np.maximum(params["delta_nlos_db"], params["delta_los_db"])
    for pos_key in ("P_u", "env_a", "env_b", "bandwidth", "carrier_freq", "data_size_bits"):
        if np.any(params[pos_key] <= 0.0):
            raise ValueError(f"Tham số '{pos_key}' phải lớn hơn 0.")
    params["noise_power_w"] = 10.0 ** ((params["noise_power_dbm"] - 30.0) / 10.0)
    return params


def _place_v0_annotation(
    fig: plt.Figure,
    ax: plt.Axes,
    v0: np.ndarray,
    sn_2d: np.ndarray,
) -> None:
    """Tự động chọn vị trí đặt nhãn v_0 sao cho không che các sensor lân cận."""
    label = rf"$v_0$({v0[0]:.0f}, {v0[1]:.0f})"
    ann = ax.annotate(
        label,
        xy=(v0[0], v0[1]),
        xytext=(16, 16),
        textcoords="offset points",
        fontsize=9,
        fontweight="bold",
        color="#b10026",
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e31a1c", alpha=0.92),
        arrowprops=dict(arrowstyle="-", color="#e31a1c", lw=0.9, shrinkA=0, shrinkB=7),
        zorder=6,
    )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bb_init = ann.get_bbox_patch().get_window_extent(renderer=renderer)
    box_w, box_h = bb_init.width, bb_init.height

    sn_px = ax.transData.transform(sn_2d) if len(sn_2d) > 0 else np.empty((0, 2))
    v0_px = ax.transData.transform(v0)
    ax_bb = ax.get_window_extent(renderer=renderer)
    margin_px = 6.0
    node_pad_px = 7.0

    candidates = []
    for dist in (22, 36, 52, 70, 92):
        for ang_deg in (45, 135, -45, -135, 0, 90, 180, -90,
                        25, 65, 115, 155, -25, -65, -115, -155):
            rad = np.deg2rad(ang_deg)
            dx = dist * np.cos(rad)
            dy = dist * np.sin(rad)
            ha = "left" if np.cos(rad) > 0.2 else ("right" if np.cos(rad) < -0.2 else "center")
            va = "bottom" if np.sin(rad) > 0.2 else ("top" if np.sin(rad) < -0.2 else "center")
            candidates.append((dx, dy, ha, va, dist))

    pt_to_px = fig.dpi / 72.0
    best_score = -np.inf
    best_cfg = (22.0, 22.0, "left", "bottom")

    for dx_pt, dy_pt, ha, va, dist in candidates:
        anc_x = v0_px[0] + dx_pt * pt_to_px
        anc_y = v0_px[1] + dy_pt * pt_to_px
        if ha == "left":
            x0, x1 = anc_x, anc_x + box_w
        elif ha == "right":
            x0, x1 = anc_x - box_w, anc_x
        else:
            x0, x1 = anc_x - box_w / 2.0, anc_x + box_w / 2.0
        if va == "bottom":
            y0, y1 = anc_y, anc_y + box_h
        elif va == "top":
            y0, y1 = anc_y - box_h, anc_y
        else:
            y0, y1 = anc_y - box_h / 2.0, anc_y + box_h / 2.0

        inside = (
            x0 >= ax_bb.x0 + margin_px
            and x1 <= ax_bb.x1 - margin_px
            and y0 >= ax_bb.y0 + margin_px
            and y1 <= ax_bb.y1 - margin_px
        )
        if not inside:
            continue

        if len(sn_px) > 0:
            dx_box = np.maximum(np.maximum(x0 - sn_px[:, 0], 0.0), sn_px[:, 0] - x1)
            dy_box = np.maximum(np.maximum(y0 - sn_px[:, 1], 0.0), sn_px[:, 1] - y1)
            dists = np.hypot(dx_box, dy_box)
            n_overlap = int(np.sum(dists < node_pad_px))
            min_clear = float(np.min(dists))
        else:
            n_overlap = 0
            min_clear = 100.0

        score = (-1000.0 * n_overlap) + min(min_clear, 24.0) - 0.12 * dist
        if score > best_score:
            best_score = score
            best_cfg = (dx_pt, dy_pt, ha, va)
            if n_overlap == 0 and min_clear >= 10.0 and dist <= 40:
                break

    ann.set_position((best_cfg[0], best_cfg[1]))
    ann.set_ha(best_cfg[2])
    ann.set_va(best_cfg[3])


def _apply_area_axes_style(ax: plt.Axes, area_width: float, area_height: float,
                           pad_ratio: float = 0.03) -> None:
    """Nới lề trục ~3% tránh cắt điểm biên và vẽ khung ranh giới thực [0, W] x [0, H]."""
    pad_x = area_width * pad_ratio
    pad_y = area_height * pad_ratio
    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            area_width,
            area_height,
            fill=False,
            edgecolor="#666666",
            linestyle=":",
            linewidth=0.95,
            alpha=0.85,
            zorder=1,
        )
    )
    ax.set_xlim(-pad_x, area_width + pad_x)
    ax.set_ylim(-pad_y, area_height + pad_y)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Tọa độ X (m)")
    ax.set_ylabel("Tọa độ Y (m)")
    ax.grid(True, linestyle="--", alpha=0.45)


def plot_sensor_topology(
    sn_spacetime: np.ndarray,
    data_center_pos: np.ndarray,
    area_width: float,
    area_height: float,
    sensor_params: dict | None = None,
    cp_coords_2d: np.ndarray | None = None,
    cp_to_sns: dict | None = None,
    title_prefix: str = "Sơ đồ khu vực",
    save_path: str | Path = "topology_map.png",
) -> Path:
    """Vẽ sơ đồ vị trí sensor (tô màu theo P_u), trung tâm dữ liệu v_0 và (tùy chọn) CP."""
    sn_2d = sn_spacetime[:, :2]
    v0 = data_center_pos[:2]
    show_clusters = (
        cp_coords_2d is not None and cp_to_sns is not None and len(cp_coords_2d) > 0
    )

    n_cols = 2 if show_clusters else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(7.8 * n_cols, 6.4), squeeze=False)

    ax0 = axes[0, 0]
    pu_vals = sensor_params["P_u"] if sensor_params is not None else None
    pu_varies = pu_vals is not None and not np.isclose(pu_vals.min(), pu_vals.max())

    if pu_varies:
        sc = ax0.scatter(
            sn_2d[:, 0], sn_2d[:, 1],
            c=pu_vals, cmap="viridis", s=58,
            edgecolors="black", linewidths=0.5, alpha=0.92, zorder=3,
            label=f"Nút cảm biến (M = {len(sn_2d)})"
        )
        divider = make_axes_locatable(ax0)
        cax = divider.append_axes("right", size="4.2%", pad=0.12)
        cbar = fig.colorbar(sc, cax=cax)
        cbar.set_label(r"Công suất phát $P_u$ (W)", fontsize=10)
    else:
        lbl = f"Nút cảm biến (M = {len(sn_2d)})"
        if pu_vals is not None:
            lbl += rf", $P_u$ = {pu_vals[0]:.3f} W"
        ax0.scatter(
            sn_2d[:, 0], sn_2d[:, 1],
            color="#1f77b4", s=52,
            edgecolors="black", linewidths=0.5, alpha=0.9, zorder=3,
            label=lbl
        )

    ax0.scatter(
        [v0[0]], [v0[1]], marker="*", s=340,
        color="#e31a1c", edgecolors="black", linewidths=1.0, zorder=5,
        label=rf"Trung tâm dữ liệu $v_0$ ({v0[0]:.0f}, {v0[1]:.0f})"
    )

    _apply_area_axes_style(ax0, area_width, area_height, pad_ratio=0.03)
    panel_prefix = "(a) " if show_clusters else ""
    ax0.set_title(
        rf"{panel_prefix}{title_prefix} — Vị trí SN & $\mathbf{{v}}_{{\mathbf{{0}}}}$",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax0.legend(loc="best", fontsize=8.8, framealpha=0.92)

    if show_clusters:
        ax1 = axes[0, 1]
        n_cps = len(cp_coords_2d)
        n_colors = 10 if n_cps <= 10 else 20
        cmap = plt.get_cmap("tab10") if n_cps <= 10 else plt.get_cmap("tab20")
        for cp_id, sn_list in sorted(cp_to_sns.items()):
            if not sn_list:
                continue
            color = cmap(cp_id % n_colors)
            pts = sn_2d[sn_list]
            cp_xy = cp_coords_2d[cp_id]
            for p in pts:
                ax1.plot(
                    [p[0], cp_xy[0]], [p[1], cp_xy[1]],
                    color=color, linestyle="--", linewidth=0.8, alpha=0.55, zorder=2
                )
            ax1.scatter(
                pts[:, 0], pts[:, 1], color=color, s=42,
                edgecolors="black", linewidths=0.35, alpha=0.9, zorder=3
            )
            ax1.scatter(
                [cp_xy[0]], [cp_xy[1]], marker="D", s=85,
                color=color, edgecolors="black", linewidths=1.2, zorder=4
            )

        ax1.scatter(
            [], [], marker="D", s=80, color="white", edgecolors="black",
            linewidths=1.2, label=f"Điểm thu thập CP (L = {len(cp_coords_2d)})"
        )
        ax1.scatter(
            [v0[0]], [v0[1]], marker="*", s=340,
            color="#e31a1c", edgecolors="black", linewidths=1.0, zorder=5,
            label=rf"Trung tâm dữ liệu $v_0$ ({v0[0]:.0f}, {v0[1]:.0f})"
        )
        _apply_area_axes_style(ax1, area_width, area_height, pad_ratio=0.03)
        divider1 = make_axes_locatable(ax1)
        spacer1 = divider1.append_axes("right", size="4.2%", pad=0.12)
        spacer1.set_axis_off()
        ax1.set_title(
            f"(b) Phân cụm SCADC & vị trí CP (L = {len(cp_coords_2d)})",
            fontsize=11.5,
            fontweight="bold",
            pad=12,
        )
        ax1.legend(loc="best", fontsize=8.8, framealpha=0.92)

    plt.tight_layout(w_pad=2.4)
    _place_v0_annotation(fig, ax0, v0, sn_2d)

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return save_path


if __name__ == "__main__":
    root_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Xem trước sơ đồ sensor và trung tâm dữ liệu từ file JSON."
    )
    parser.add_argument("--config", default="configs/config.json",
                        help="Đường dẫn file JSON cấu hình.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Ghi đè seed xem trước.")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root_dir / cfg_path
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    env_cfg = raw["environment"]
    ch_cfg = raw["sensor_and_channel"]
    exp_cfg = raw["experiment"]

    seed_val = (
        args.seed if args.seed is not None
        else int(exp_cfg["base_seed"]) + int(exp_cfg.get("topology_seed_index", 0))
    )
    rng = np.random.default_rng(seed_val)
    W, H = float(env_cfg["area_width"]), float(env_cfg["area_height"])
    v0 = resolve_point(env_cfg["data_center_pos"], W, H)
    sn_spacetime = generate_sensor_nodes(env_cfg, rng)
    sensor_params = sample_sensor_channel_params(ch_cfg, int(env_cfg["M"]), rng)

    base_out = Path(raw.get("output_dir", "results"))
    if not base_out.is_absolute():
        base_out = root_dir / base_out
    out_file = (
        base_out
        / raw.get("scenario_name", "default")
        / "figures"
        / f"topology_preview_seed{seed_val}.png"
    )
    saved = plot_sensor_topology(
        sn_spacetime=sn_spacetime,
        data_center_pos=v0,
        area_width=W,
        area_height=H,
        sensor_params=sensor_params,
        title_prefix=format_topology_title(env_cfg["distribution"]["type"], seed_val),
        save_path=out_file,
    )
    print(f"Đã xuất sơ đồ: {saved}")