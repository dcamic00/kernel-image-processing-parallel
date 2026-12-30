from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

LABELS = {
    "cpp:seq": "C++ seq (SoA)",
    "cpp:omp_aos": "C++ OpenMP AoS",
    "cpp:omp_soa": "C++ OpenMP SoA+AVX2",
    "cpp:omp_sep": "C++ OpenMP Sep+AVX2",
    "python:numpy_2d": "Py NumPy 2D",
    "python:numpy_sep": "Py NumPy Sep",
    "python:mp_2d": "Py multiprocessing 2D",
    "python:mp_sep": "Py multiprocessing Sep",
    "python:joblib_sep": "Py Joblib Sep",
    "python:numba_2d": "Py Numba 2D",
    "python:numba_sep": "Py Numba Sep",
}

COLORS = {
    "cpp:seq": "#4a5568",
    "cpp:omp_aos": "#d97706",
    "cpp:omp_soa": "#2563eb",
    "cpp:omp_sep": "#059669",
    "python:numpy_2d": "#9ca3af",
    "python:numpy_sep": "#6b7280",
    "python:mp_2d": "#dc2626",
    "python:mp_sep": "#ea580c",
    "python:joblib_sep": "#db2777",
    "python:numba_2d": "#7c3aed",
    "python:numba_sep": "#0891b2",
}

MARKERS = {
    "cpp:omp_aos": "s",
    "cpp:omp_soa": "o",
    "cpp:omp_sep": "^",
    "python:mp_2d": "v",
    "python:mp_sep": "D",
    "python:joblib_sep": "P",
    "python:numba_2d": "X",
    "python:numba_sep": "*",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
})


def load_bench_csv(name: str) -> pd.DataFrame | None:
    p = RESULTS_DIR / name
    if not p.exists():
        print(f"  [SKIP] No existe {p}")
        return None
    df = pd.read_csv(p)
    df = df.drop_duplicates(
        subset=["lang", "mode", "filter", "width", "height", "threads", "schedule", "chunk"],
        keep="last",
    ).copy()
    df["key"] = df["lang"] + ":" + df["mode"]
    df["ms_per_iter"] = df["median_ms"] / df["iters"]
    df["mean_ms_iter"] = df["mean_ms"] / df["iters"]
    df["std_ms_iter"] = df["std_ms"] / df["iters"]
    df["mpix_s"] = (df["width"] * df["height"] / 1e6) / (df["ms_per_iter"] / 1000.0)
    return df


def format_speedup(sp: float) -> str:
    if sp < 0.01:
        return f"{sp:.3f}x"
    if sp < 1.0:
        return f"{sp:.2f}x"
    return f"{sp:.1f}x"


def save_fig(fig: plt.Figure, filename: str) -> None:
    out = PLOTS_DIR / filename
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {out}")


def add_hybrid_markers(ax: plt.Axes, show_labels: bool = True) -> None:
    ax.axvline(4, color="#64748b", linestyle=":", linewidth=1.1, alpha=0.8)
    ax.axvline(10, color="#64748b", linestyle=":", linewidth=1.1, alpha=0.8)
    if show_labels:
        trans = ax.get_xaxis_transform()
        label_kw = dict(
            transform=trans,
            fontsize=7.8,
            color="#475569",
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82),
        )
        ax.text(4.12, 0.975, "2P SMT", **label_kw)
        ax.text(10.12, 0.975, "10C", **label_kw)


def plot_exp1_scaling(df: pd.DataFrame) -> None:
    # 1) Tiempo vs hilos (escala log)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    par_keys = [
        "cpp:omp_sep", "cpp:omp_soa", "cpp:omp_aos",
        "python:numba_sep", "python:numba_2d",
        "python:mp_sep", "python:joblib_sep", "python:mp_2d",
    ]
    for k in par_keys:
        sub = df[df["key"] == k].sort_values("threads")
        if sub.empty:
            continue
        ax.plot(
            sub["threads"], sub["ms_per_iter"],
            label=LABELS.get(k, k), color=COLORS.get(k),
            marker=MARKERS.get(k, "o"), linewidth=2.0, markersize=6.5,
        )

    for base_k, ls in [("cpp:seq", "--"), ("python:numpy_2d", ":"), ("python:numpy_sep", "-.")]:
        sub = df[df["key"] == base_k].sort_values("threads")
        if not sub.empty:
            y = float(sub["ms_per_iter"].iloc[0])
            ax.axhline(
                y, color=COLORS.get(base_k), linestyle=ls, linewidth=1.4,
                label=f"{LABELS[base_k]} ({y:.1f} ms)",
            )

    ax.set_yscale("log")
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin * 0.72, ymax * 1.55)
    add_hybrid_markers(ax)

    ax.set_xticks([1, 2, 4, 8, 10, 12])
    ax.set_xlabel("Hilos / Procesos")
    ax.set_ylabel("Tiempo mediano por pasada (ms, escala log)")
    ax.set_title("Escalado fuerte en 1080p (gauss9) — i7-1255U (2P + 8E / 12 hilos)")
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5)
    save_fig(fig, "01_strong_scaling_time.png")

    # 2) Speedup propio (relativo a T=1 del mismo modo) y Eficiencia paralela
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.3))
    threads_ref = np.array([1, 2, 4, 8, 10, 12], dtype=float)
    ax1.plot(threads_ref, threads_ref, "k--", linewidth=1.2, alpha=0.6)
    ax2.axhline(100, color="k", linestyle="--", linewidth=1.2, alpha=0.6, label="Ideal (S = p / 100%)")

    max_sp = 12.0
    max_eff = 100.0
    for k in par_keys:
        sub = df[df["key"] == k].sort_values("threads")
        t1_rows = sub[sub["threads"] == 1]
        if sub.empty or t1_rows.empty:
            continue
        t1 = float(t1_rows["ms_per_iter"].iloc[0])
        sp = t1 / sub["ms_per_iter"].to_numpy()
        eff = (sp / sub["threads"].to_numpy()) * 100.0
        max_sp = max(max_sp, float(np.max(sp)))
        max_eff = max(max_eff, float(np.max(eff)))
        ax1.plot(
            sub["threads"], sp, label=LABELS[k], color=COLORS[k],
            marker=MARKERS.get(k, "o"), linewidth=2.0, markersize=6,
        )
        ax2.plot(
            sub["threads"], eff, label=LABELS[k], color=COLORS[k],
            marker=MARKERS.get(k, "o"), linewidth=2.0, markersize=6,
        )

    ax1.set_ylim(0, max(12.8, max_sp * 1.18))
    ax2.set_ylim(0, max(105.0, max_eff) * 1.18)

    for ax in (ax1, ax2):
        add_hybrid_markers(ax)
        ax.set_xticks([1, 2, 4, 8, 10, 12])
        ax.set_xlabel("Hilos / Procesos")

    ax1.set_ylabel("Speedup propio (T1 / Tp)")
    ax1.set_title("Speedup paralelo puro (1080p, gauss9)")
    ax2.set_ylabel("Eficiencia paralela (%)")
    ax2.set_title("Eficiencia paralela (1080p, gauss9)")
    ax2.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5)
    save_fig(fig, "02_strong_scaling_speedup_efficiency.png")


def plot_breakdown(df1: pd.DataFrame, df2: pd.DataFrame | None) -> None:
    specs = [
        ("cpp:seq", 1, "C++ seq\n(SoA, 1T)"),
        ("cpp:omp_soa", 1, "C++ SoA\n(AVX2, 1T)"),
        ("cpp:omp_aos", 12, "C++ AoS\n(12T)"),
        ("cpp:omp_soa", 12, "C++ SoA\n(AVX2, 12T)"),
        ("cpp:omp_sep", 1, "C++ Sep\n(AVX2, 1T)"),
        ("cpp:omp_sep", 12, "C++ Sep\n(AVX2, 12T)"),
        ("python:numpy_2d", 1, "Py NumPy\n2D (1T)"),
        ("python:numpy_sep", 1, "Py NumPy\nSep (1T)"),
        ("python:mp_sep", 12, "Py mp\nSep (12P)"),
        ("python:numba_2d", 12, "Py Numba\n2D (12T)"),
        ("python:numba_sep", 12, "Py Numba\nSep (12T)"),
    ]

    panels = [("1080p (1920x1080)", df1)]
    if df2 is not None:
        panels.append(("4K (3840x2160)", df2))

    fig, axes = plt.subplots(1, len(panels), figsize=(6.9 * len(panels), 5.6))
    if len(panels) == 1:
        axes = [axes]

    for ax, (title, df) in zip(axes, panels):
        labels, vals, colors = [], [], []
        seq_rows = df[(df["key"] == "cpp:seq") & (df["threads"] == 1)]
        t_seq = float(seq_rows["ms_per_iter"].iloc[0]) if not seq_rows.empty else None
        for key, thr, lbl in specs:
            sub = df[(df["key"] == key) & (df["threads"] == thr)]
            if sub.empty:
                continue
            labels.append(lbl)
            vals.append(float(sub["ms_per_iter"].iloc[0]))
            colors.append(COLORS.get(key, "#334155"))

        if not vals:
            continue

        y_pos = np.arange(len(labels))
        bars = ax.barh(y_pos, vals, color=colors, height=0.68)
        ax.set_yticks(y_pos, labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlabel("Tiempo mediano por pasada (ms, escala log)")
        ax.set_title(f"Comparativa global — {title} (gauss9)")

        vmin, vmax = min(vals), max(vals)
        span = max(np.log10(vmax / vmin), 1.5) if vmin > 0 and vmax > vmin else 2.0
        ax.set_xlim(vmin * 0.65, vmax * (10 ** (0.34 * span)))

        for bar, v in zip(bars, vals):
            sp_txt = f" ({format_speedup(t_seq / v)})" if t_seq and v > 0 else ""
            ax.annotate(
                f"{v:.1f} ms{sp_txt}",
                xy=(v, bar.get_y() + bar.get_height() / 2),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=7.8,
            )

    plt.tight_layout()
    save_fig(fig, "03_layout_and_simd_vs_omp.png")


def plot_exp3_scheduling(df: pd.DataFrame) -> None:
    modes = [
        ("omp_soa", "C++ OpenMP SoA+AVX2 (4K, 12T)"),
        ("omp_sep", "C++ OpenMP Sep+AVX2 (4K, 12T)"),
    ]
    chunks = [0, 1, 8, 32, 64]
    chunk_labels = ["default(0)" if c == 0 else str(c) for c in chunks]
    scheds = [("static", "#2563eb"), ("dynamic", "#ea580c"), ("guided", "#059669")]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    x = np.arange(len(chunks))
    w = 0.25

    for ax, (mode, title) in zip(axes, modes):
        sub_m = df[df["mode"] == mode]
        all_vals = []
        for idx, (sched, color) in enumerate(scheds):
            vals = []
            for c in chunks:
                r = sub_m[(sub_m["schedule"] == sched) & (sub_m["chunk"] == c)]
                vals.append(float(r["ms_per_iter"].iloc[0]) if not r.empty else np.nan)
            bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=color, label=sched)
            for bar, v in zip(bars, vals):
                if np.isfinite(v):
                    all_vals.append(v)
                    ax.annotate(
                        f"{v:.1f}",
                        xy=(bar.get_x() + bar.get_width() / 2, v),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=7.0,
                        rotation=90,
                    )

        peak = max(all_vals) if all_vals else 1.0
        ax.set_xticks(x, chunk_labels)
        ax.set_xlabel("Tamaño de chunk OpenMP")
        ax.set_ylabel("Tiempo mediano por pasada (ms)")
        ax.set_title(title)
        ax.set_ylim(0, peak * 1.48)
        ax.legend(
            title="Schedule",
            ncol=3,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            fontsize=8.5,
            title_fontsize=8.5,
            frameon=True,
        )

    plt.tight_layout()
    save_fig(fig, "04_scheduling_comparison.png")


def plot_exp4_kernels(df: pd.DataFrame) -> None:
    order = ["sharpen", "box3", "gauss3", "gauss9", "gauss15"]
    flabels = ["sharpen\n(3x3)", "box3\n(3x3)", "gauss3\n(3x3)", "gauss9\n(9x9)", "gauss15\n(15x15)"]
    keys = [
        "cpp:seq", "cpp:omp_aos", "cpp:omp_soa", "cpp:omp_sep",
        "python:numpy_2d", "python:numpy_sep", "python:numba_2d", "python:numba_sep",
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.55, 1.0]},
    )
    x = np.arange(len(order))

    for k in keys:
        ys, xs = [], []
        for i, flt in enumerate(order):
            sub = df[(df["key"] == k) & (df["filter"] == flt)]
            if not sub.empty:
                xs.append(i)
                ys.append(float(sub["ms_per_iter"].iloc[0]))
        if xs:
            ax1.plot(
                xs, ys, marker="o", linewidth=2.0, markersize=6,
                color=COLORS.get(k), label=LABELS.get(k, k),
            )

    ax1.set_yscale("log")
    ax1.set_xticks(x, flabels)
    ax1.set_ylabel("Tiempo mediano por pasada (ms, escala log)")
    ax1.set_title("Impacto del tamaño de kernel (1080p, 12 hilos)")
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        fontsize=7.8,
        ncol=3,
        frameon=True,
    )

    # Panel derecho: aceleración real de separable frente a 2D
    sep_order = ["box3", "gauss3", "gauss9", "gauss15"]
    sep_labels = ["box3\n(3x3)", "gauss3\n(3x3)", "gauss9\n(9x9)", "gauss15\n(15x15)"]
    sep_x = np.arange(len(sep_order))
    pairs = [
        ("C++ Sep / SoA", "cpp:omp_soa", "cpp:omp_sep", "#059669"),
        ("Py NumPy Sep / 2D", "python:numpy_2d", "python:numpy_sep", "#6b7280"),
        ("Py Numba Sep / 2D", "python:numba_2d", "python:numba_sep", "#0891b2"),
    ]
    # Línea teórica K^2 / (2K) = K / 2
    theo = [3 / 2, 3 / 2, 9 / 2, 15 / 2]

    all_bars = []
    all_ratio_vals = []
    bw = 0.25
    for idx, (lbl, k2d, ksep, col) in enumerate(pairs):
        ratios = []
        for flt in sep_order:
            r2 = df[(df["key"] == k2d) & (df["filter"] == flt)]
            rs = df[(df["key"] == ksep) & (df["filter"] == flt)]
            ratios.append(
                float(r2["ms_per_iter"].iloc[0]) / float(rs["ms_per_iter"].iloc[0])
                if (not r2.empty and not rs.empty) else np.nan
            )
        bars = ax2.bar(sep_x + (idx - 1) * bw, ratios, width=bw, color=col, label=lbl, zorder=2)
        for i, (bar, v) in enumerate(zip(bars, ratios)):
            if np.isfinite(v):
                all_ratio_vals.append(v)
                all_bars.append((i, bar, v))

    ax2.plot(
        sep_x, theo, "k--", marker="s", markersize=4.5, linewidth=1.3,
        label="Teórico K/2", zorder=4,
    )

    y_max_ref = max(max(all_ratio_vals, default=0.0), max(theo))
    ax2.set_ylim(0, y_max_ref * 1.25)

    marker_half_h = 0.025 * y_max_ref
    bbox_lbl = dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.82)
    for i, bar, v in all_bars:
        cx = bar.get_x() + bar.get_width() / 2
        theo_val = theo[i]
        diff_below_theo = theo_val - v
        if 0 < diff_below_theo <= 0.10 * y_max_ref:
            if v >= 0.18 * y_max_ref:
                y_txt = min(v, theo_val - marker_half_h) - 0.015 * y_max_ref
                ax2.text(
                    cx, y_txt, f"{v:.1f}x", ha="center", va="top",
                    fontsize=6.8, color="white", fontweight="bold", zorder=5,
                )
            else:
                ax2.text(
                    cx, theo_val + 0.04 * y_max_ref, f"{v:.1f}x", ha="center", va="bottom",
                    fontsize=6.8, color="#1e293b", bbox=bbox_lbl, zorder=5,
                )
        elif abs(v - theo_val) < 0.03 * y_max_ref:
            ax2.text(
                cx, max(v, theo_val) + 0.04 * y_max_ref, f"{v:.1f}x", ha="center", va="bottom",
                fontsize=6.8, color="#1e293b", bbox=bbox_lbl, zorder=5,
            )
        else:
            ax2.text(
                cx, v + 0.018 * y_max_ref, f"{v:.1f}x", ha="center", va="bottom",
                fontsize=6.8, color="#1e293b", bbox=bbox_lbl, zorder=5,
            )

    ax2.set_xticks(sep_x, sep_labels)
    ax2.set_ylabel("Speedup algorítmico (2D / Separable)")
    ax2.set_title("Ganancia separable vs teórica K/2")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    plt.tight_layout()
    save_fig(fig, "05_kernel_size_impact.png")


def plot_resolution(df1: pd.DataFrame, df2: pd.DataFrame) -> None:
    specs = [
        ("cpp:seq", 1, "C++ seq"),
        ("cpp:omp_aos", 12, "C++ AoS\n(12T)"),
        ("cpp:omp_soa", 12, "C++ SoA\n(12T)"),
        ("cpp:omp_sep", 12, "C++ Sep\n(12T)"),
        ("python:numpy_2d", 1, "NumPy 2D"),
        ("python:numpy_sep", 1, "NumPy Sep"),
        ("python:mp_sep", 12, "mp Sep\n(12P)"),
        ("python:numba_2d", 12, "Numba 2D\n(12T)"),
        ("python:numba_sep", 12, "Numba Sep\n(12T)"),
    ]
    labels, mp_1080, mp_4k = [], [], []
    for k, thr, lbl in specs:
        r1 = df1[(df1["key"] == k) & (df1["threads"] == thr)]
        r2 = df2[(df2["key"] == k) & (df2["threads"] == thr)]
        if r1.empty or r2.empty:
            continue
        labels.append(lbl)
        mp_1080.append(float(r1["mpix_s"].iloc[0]))
        mp_4k.append(float(r2["mpix_s"].iloc[0]))

    if not labels:
        return

    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    b1 = ax.bar(x - w / 2, mp_1080, width=w, color="#2563eb", label="1080p (~25 MB/buffer, float32 planar)")
    b2 = ax.bar(x + w / 2, mp_4k, width=w, color="#059669", label="4K (~100 MB/buffer, float32 planar)")

    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            txt = f"{v:.0f}" if v >= 10 else f"{v:.1f}"
            ax.annotate(
                txt,
                xy=(bar.get_x() + bar.get_width() / 2, v),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    max_v = max(max(mp_1080), max(mp_4k))
    ax.set_ylim(0, max_v * 1.25)
    ax.set_xticks(x, labels, fontsize=8.8)
    ax.set_ylabel("Throughput (Megapíxeles / s)")
    ax.set_title("Rendimiento en 1080p vs 4K (gauss9) — Amortización del overhead (ambos > L3 de 12 MB)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=2, fontsize=8.8, frameon=True)
    save_fig(fig, "06_resolution_1080p_vs_4k.png")


def _annotate_batch_pair(
    ax: plt.Axes,
    pts_by_mode: dict[str, dict[int, float]],
    colors_by_mode: dict[str, str],
    fmt: str,
    y_max: float,
    shared_first: bool,
) -> None:
    bbox_kw = dict(boxstyle="round,pad=0.1", facecolor="white", edgecolor="none", alpha=0.82)
    all_w = sorted({w for d in pts_by_mode.values() for w in d})
    for w in all_w:
        present = [(m, pts_by_mode[m][w]) for m in ("mp", "joblib") if w in pts_by_mode.get(m, {})]
        if not present:
            continue
        if shared_first and w == 1:
            _, v = present[0]
            ax.annotate(
                fmt.format(v), xy=(w, v), xytext=(0, 7),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=7.2, color="#334155", bbox=bbox_kw, zorder=5,
            )
        elif len(present) == 2:
            (m1, v1), (m2, v2) = present
            if abs(v1 - v2) <= 0.14 * y_max:
                (hi_m, hi_v), (lo_m, lo_v) = ((m1, v1), (m2, v2)) if v1 >= v2 else ((m2, v2), (m1, v1))
                if lo_v > 0.16 * y_max:
                    ax.annotate(
                        fmt.format(hi_v), xy=(w, hi_v), xytext=(0, 8),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.2, color=colors_by_mode[hi_m], bbox=bbox_kw, zorder=5,
                    )
                    ax.annotate(
                        fmt.format(lo_v), xy=(w, lo_v), xytext=(0, -10),
                        textcoords="offset points", ha="center", va="top",
                        fontsize=7.2, color=colors_by_mode[lo_m], bbox=bbox_kw, zorder=5,
                    )
                else:
                    ax.annotate(
                        fmt.format(lo_v), xy=(w, lo_v), xytext=(0, 6),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.2, color=colors_by_mode[lo_m], bbox=bbox_kw, zorder=5,
                    )
                    ax.annotate(
                        fmt.format(hi_v), xy=(w, hi_v), xytext=(0, 17),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.2, color=colors_by_mode[hi_m], bbox=bbox_kw, zorder=5,
                    )
            else:
                for m, v in present:
                    ax.annotate(
                        fmt.format(v), xy=(w, v), xytext=(0, 7),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=7.2, color=colors_by_mode[m], bbox=bbox_kw, zorder=5,
                    )
        else:
            m, v = present[0]
            ax.annotate(
                fmt.format(v), xy=(w, v), xytext=(0, 7),
                textcoords="offset points", ha="center", va="bottom",
                fontsize=7.2, color=colors_by_mode[m], bbox=bbox_kw, zorder=5,
            )


def plot_batch() -> None:
    p = RESULTS_DIR / "exp5_batch_1080p.csv"
    if not p.exists():
        print(f"  [SKIP] No existe {p}")
        return
    df = pd.read_csv(p)
    df = df.drop_duplicates(subset=["mode", "workers"], keep="last").copy()

    seq_row = df[df["mode"] == "seq"]
    t_seq = float(seq_row["median_ms"].iloc[0]) if not seq_row.empty else None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))
    series_specs = [
        ("mp", "multiprocessing.Pool", "#ea580c", "D", "-", 3),
        ("joblib", "Joblib (loky)", "#db2777", "P", "--", 4),
    ]
    colors_by_mode = {m: col for m, _, col, _, _, _ in series_specs}
    time_pts: dict[str, dict[int, float]] = {}
    sp_pts: dict[str, dict[int, float]] = {}
    all_workers: set[int] = {1} if t_seq is not None else set()

    for mode, lbl, col, mk, ls, z in series_specs:
        xs, ys, sps = [], [], []
        time_pts[mode] = {}
        sp_pts[mode] = {}
        if t_seq is not None:
            xs.append(1)
            ys.append(t_seq / 1000.0)
            sps.append(1.0)
            time_pts[mode][1] = t_seq / 1000.0
            sp_pts[mode][1] = 1.0
        sub = df[df["mode"] == mode].sort_values("workers")
        for _, r in sub.iterrows():
            w = int(r["workers"])
            if t_seq is not None and w == 1:
                continue
            tm = float(r["median_ms"])
            xs.append(w)
            ys.append(tm / 1000.0)
            time_pts[mode][w] = tm / 1000.0
            all_workers.add(w)
            if t_seq is not None:
                sp = t_seq / tm
                sps.append(sp)
                sp_pts[mode][w] = sp

        ax1.plot(
            xs, ys, marker=mk, linestyle=ls, linewidth=2.1,
            markersize=6.5, color=col, label=lbl, zorder=z,
        )
        if t_seq is not None:
            ax2.plot(
                xs, sps, marker=mk, linestyle=ls, linewidth=2.1,
                markersize=6.5, color=col, label=lbl, zorder=z,
            )

    workers_sorted = sorted(all_workers) if all_workers else [1, 2, 4, 8, 12]
    all_times = [v for d in time_pts.values() for v in d.values()]
    y1_max = max(all_times) if all_times else 1.0
    ax1.set_ylim(0, y1_max * 1.22)
    ax1.set_xlim(min(workers_sorted) - 0.6, max(workers_sorted) + 0.8)
    _annotate_batch_pair(ax1, time_pts, colors_by_mode, "{:.2f} s", y1_max * 1.22, t_seq is not None)

    ax1.set_xticks(workers_sorted)
    ax1.set_xlabel("Procesos (workers)")
    ax1.set_ylabel("Tiempo total lote de 16 PNG 1080p (s)")
    ax1.set_title("Tiempo total por lote (I/O PNG + gauss9 sep)")
    ax1.legend(handlelength=2.8, loc="upper right", frameon=True)

    ax2.plot(workers_sorted, workers_sorted, "k--", linewidth=1.2, alpha=0.5, label="Lineal ideal")
    all_sps = [v for d in sp_pts.values() for v in d.values()]
    y2_max = max(max(workers_sorted), max(all_sps, default=1.0))
    ax2.set_ylim(0, y2_max * 1.18)
    ax2.set_xlim(min(workers_sorted) - 0.6, max(workers_sorted) + 0.8)
    if t_seq is not None:
        _annotate_batch_pair(ax2, sp_pts, colors_by_mode, "{:.2f}x", y2_max * 1.18, True)

    ax2.set_xticks(workers_sorted)
    ax2.set_xlabel("Procesos (workers)")
    ax2.set_ylabel("Speedup vs ejecución secuencial")
    ax2.set_title("Escalado de procesamiento por lote (16 × 1080p)")
    ax2.legend(handlelength=2.8, loc="upper left", frameon=True)

    plt.tight_layout()
    save_fig(fig, "07_batch_processing.png")


def write_summary_md(df1: pd.DataFrame, df2: pd.DataFrame | None) -> None:
    out_md = RESULTS_DIR / "summary_table.md"
    lines = ["# Resumen de resultados (gauss9)\n"]

    for title, df in [("1080p (1920x1080)", df1)] + ([("4K (3840x2160)", df2)] if df2 is not None else []):
        lines.append(f"\n## {title}\n")
        lines.append(
            "| Implementación | Hilos/Proc | Mediana (ms/iter) | Media (ms/iter) | Std (ms) | MP/s | Speedup vs C++ seq | Speedup vs NumPy 2D |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

        seq_sub = df[(df["key"] == "cpp:seq") & (df["threads"] == 1)]
        np2_sub = df[(df["key"] == "python:numpy_2d") & (df["threads"] == 1)]
        t_cpp_seq = float(seq_sub["ms_per_iter"].iloc[0]) if not seq_sub.empty else None
        t_np2 = float(np2_sub["ms_per_iter"].iloc[0]) if not np2_sub.empty else None

        rows_sel = [
            ("cpp:seq", 1),
            ("cpp:omp_aos", 1), ("cpp:omp_aos", 12),
            ("cpp:omp_soa", 1), ("cpp:omp_soa", 4), ("cpp:omp_soa", 10), ("cpp:omp_soa", 12),
            ("cpp:omp_sep", 1), ("cpp:omp_sep", 4), ("cpp:omp_sep", 10), ("cpp:omp_sep", 12),
            ("python:numpy_2d", 1), ("python:numpy_sep", 1),
            ("python:mp_2d", 12), ("python:mp_sep", 12), ("python:joblib_sep", 12),
            ("python:numba_2d", 1), ("python:numba_2d", 12),
            ("python:numba_sep", 1), ("python:numba_sep", 12),
        ]
        for k, thr in rows_sel:
            sub = df[(df["key"] == k) & (df["threads"] == thr)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            ms = float(r["ms_per_iter"])
            sp_cpp = format_speedup(t_cpp_seq / ms) if t_cpp_seq and ms > 0 else "N/A"
            sp_np2 = format_speedup(t_np2 / ms) if t_np2 and ms > 0 else "N/A"
            lines.append(
                f"| {LABELS.get(k, k)} | {thr} | {ms:.2f} | {float(r['mean_ms_iter']):.2f} | "
                f"{float(r['std_ms_iter']):.2f} | {float(r['mpix_s']):.1f} | "
                f"{sp_cpp} | {sp_np2} |"
            )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [OK] {out_md}")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    df1 = load_bench_csv("exp1_scaling_1080p.csv")
    df2 = load_bench_csv("exp2_scaling_4k.csv")
    df3 = load_bench_csv("exp3_scheduling_4k.csv")
    df4 = load_bench_csv("exp4_kernels_1080p.csv")

    print("Generando gráficas en results/plots/:")
    if df1 is not None:
        plot_exp1_scaling(df1)
        plot_breakdown(df1, df2)
        write_summary_md(df1, df2)
    if df1 is not None and df2 is not None:
        plot_resolution(df1, df2)
    if df3 is not None:
        plot_exp3_scheduling(df3)
    if df4 is not None:
        plot_exp4_kernels(df4)
    plot_batch()
    print("Listo.")


if __name__ == "__main__":
    main()