"""Build the report figures and results/summary_table.md from the CSV files.

Figures are drawn at their final size in the two-column report template
(3.25 in for one column, 6.875 in for the full width), so do not rescale them.
Each one is saved as PDF (for LaTeX) and PNG (for the README and the slides).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PLOTS = RESULTS / "plots"
ONE_COL, FULL = 3.25, 6.875
INK, MUTED = "#191919", "#666666"
PHYSICAL_CORES = 10  # i7-1255U: 2 P-cores (2 threads each) + 8 E-cores

# key: (label, color, marker, sequential version of the same algorithm)
SERIES = {
    "cpp:omp_aos": ("OpenMP AoS", "#f47230", "s", "cpp:omp_aos"),
    "cpp:omp_soa": ("OpenMP SoA + SIMD", "#257de0", "o", "cpp:omp_soa"),
    "cpp:omp_sep": ("OpenMP separable + SIMD", "#008a17", "^", "cpp:omp_sep"),
    "python:numba_2d": ("Numba 2D", "#6a4ce2", "X", "python:numba_2d"),
    "python:numba_sep": ("Numba separable", "#00b894", "*", "python:numba_sep"),
    "python:mp_2d": ("multiprocessing 2D", "#ec4647", "v", "python:numpy_2d"),
    "python:mp_sep": ("multiprocessing separable", "#f2a600", "D", "python:numpy_sep"),
    "python:shm_sep": ("Shared memory separable", "#257de0", "d", "python:numpy_sep"),
    "python:threads_sep": ("NumPy threads separable", "#008a17", "<", "python:numpy_sep"),
    "python:joblib_sep": ("Joblib separable", "#ee7fac", "P", "python:numpy_sep"),
}
BASELINES = {
    "cpp:seq": ("Sequential C++ (2D)", "#444444"),
    "python:numpy_2d": ("NumPy 2D", "#777777"),
    "python:numpy_sep": ("NumPy separable", "#999999"),
}
NAMES = {k: v[0] for k, v in {**SERIES, **BASELINES}.items()}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.6,
    "lines.linewidth": 1.4, "lines.markersize": 4.5, "legend.frameon": False,
    "pdf.fonttype": 42,
})


def load(name: str) -> pd.DataFrame | None:
    path = RESULTS / name
    if not path.exists():
        print(f"  [SKIP] {path} not found")
        return None
    df = pd.read_csv(path)
    if "lang" in df:
        df["key"] = df["lang"] + ":" + df["mode"]
        df["ms"] = df["median_ms"] / df["iters"]
        df["std"] = df["std_ms"] / df["iters"]
    return df


def ms(df: pd.DataFrame, key: str, **match) -> float:
    """Median time per pass of one configuration (NaN if it was not measured)."""
    sel = df[df["key"] == key]
    for col, val in match.items():
        sel = sel[sel[col] == val]
    return float(sel["ms"].iloc[0]) if len(sel) else float("nan")


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(PLOTS / f"{name}.pdf")
    fig.savefig(PLOTS / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  [OK] {name}")


def thread_axis(ax: plt.Axes, ticks) -> None:
    ax.axvline(PHYSICAL_CORES, color=MUTED, linestyle=":", linewidth=0.9, label=f"{PHYSICAL_CORES} physical cores")
    ax.set_xticks(ticks)


def fig_speedup(data: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(len(data), 2, figsize=(FULL, 2.25 * len(data) + 0.55),
                             squeeze=False, layout="constrained")
    for row, (res, df) in zip(axes, data.items()):
        for ax, lang in zip(row, ("cpp", "python")):
            ticks = sorted(df["threads"].unique())
            top = 1.0
            for key, (label, color, marker, base) in SERIES.items():
                sub = df[df["key"] == key].sort_values("threads")
                t_seq = ms(df, base, threads=1)
                if not key.startswith(lang) or len(sub) < 2 or np.isnan(t_seq):
                    continue
                speedup = t_seq / sub["ms"]
                top = max(top, speedup.max())
                ax.plot(sub["threads"], speedup, color=color, marker=marker, label=label)
            ax.plot(ticks, ticks, color=MUTED, linestyle="--", linewidth=1, label="Ideal")
            ax.set_ylim(0, top * 1.25)
            thread_axis(ax, ticks)
            ax.set_title(f"{'C++ / OpenMP' if lang == 'cpp' else 'Python'}, {res}")
            ax.set_ylabel("Speedup")
    for ax in axes[-1]:
        ax.set_xlabel("Threads" if ax is axes[-1][0] else "Threads or processes")
    for ax, x in zip(axes[0], (0.25, 0.75)):
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower left" if x < 0.5 else "outside lower right", ncol=2)
    save(fig, "speedup")


def fig_best_time(data: dict[str, pd.DataFrame]) -> None:
    """Fastest configuration of each implementation; T = threads, P = processes."""
    fig, axes = plt.subplots(1, len(data), figsize=(FULL, 3.1), sharey=True, squeeze=False, layout="constrained")
    keys = [k for k in NAMES if any((df["key"] == k).any() for df in data.values())]  # same rows in both panels
    for ax, (res, df) in zip(axes[0], data.items()):
        for y, key in enumerate(keys):
            sub = df[df["key"] == key]
            if sub.empty:
                ax.annotate("not measured", (0.02, y), xycoords=("axes fraction", "data"), va="center",
                            fontsize=7, color=MUTED)
                continue
            row = sub.nsmallest(1, "ms").iloc[0]
            unit = "P" if key.startswith(("python:mp", "python:joblib", "python:shm")) else "T"
            ax.plot(row["ms"], y, "o", color=(SERIES.get(key) or BASELINES[key])[1], markersize=6)
            ax.annotate(f"{row['ms']:.1f} ms ({int(row['threads'])}{unit})", (row["ms"], y), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7)
        ax.set_yticks(range(len(keys)), [NAMES[k] for k in keys])
        ax.set_xscale("log")
        ax.set_xlim(df["ms"].min() / 1.5, df["ms"].max() * 9)
        ax.set_title(res)
        ax.set_xlabel("Time per pass (ms, log scale)")
    axes[0][0].invert_yaxis()
    save(fig, "best_time")


def fig_breakdown(df: pd.DataFrame, simd: pd.DataFrame | None) -> None:
    """Where the total speedup comes from: loop order, SIMD, algorithm, threads."""
    sep = df[df["key"] == "cpp:omp_sep"].nsmallest(1, "ms").iloc[0]
    steps = [
        ("Sequential\n2D", ms(df, "cpp:seq", threads=1)),
        ("+ SIMD", ms(df, "cpp:omp_soa", threads=1)),
        ("+ separable", ms(df, "cpp:omp_sep", threads=1)),
        (f"+ {int(sep['threads'])} threads", float(sep["ms"])),
    ]
    if simd is not None:  # the build without SIMD separates the loop reordering from SIMD
        steps.insert(1, ("+ no\nbranches", ms(simd, "cpp_nosimd:omp_soa", width=1920)))
    last = len(steps) - 1
    vals = [v for _, v in steps]
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.3), layout="constrained")
    ax.plot(range(last + 1), vals, "-o", color="#257de0", markersize=6)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.1f} ms", (i, v), xytext=(5, 5), textcoords="offset points", ha="left", fontsize=7.5)
        if i:
            ax.annotate(f"×{vals[i - 1] / v:.1f}", (i - 0.5, np.sqrt(vals[i - 1] * v)), xytext=(-5, -9),
                        textcoords="offset points", ha="center", fontsize=8, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(vals[-1] / 2, vals[0] * 2.4)
    ax.set_xlim(-0.4, last + 0.8)
    ax.set_xticks(range(last + 1), [s for s, _ in steps], fontsize=6.5)
    ax.set_ylabel("Time per pass (ms, log scale)")
    ax.set_title(f"Total: ×{vals[0] / vals[-1]:.1f} (1080p, 9×9 Gaussian)")
    save(fig, "breakdown")


def fig_scheduling(df: pd.DataFrame) -> None:
    chunks = [0, 1, 8, 32, 64]
    colors = {"static": "#257de0", "dynamic": "#f47230", "guided": "#00b894"}
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.35), layout="constrained")
    for ax, key in zip(axes, ("cpp:omp_soa", "cpp:omp_sep")):
        for i, (sched, color) in enumerate(colors.items()):
            sub = df[(df["key"] == key) & (df["schedule"] == sched)].set_index("chunk").reindex(chunks)
            ax.bar(np.arange(5) + (i - 1) * 0.27, sub["ms"], width=0.24, color=color, label=sched,
                   yerr=sub["std"], error_kw={"elinewidth": 0.8, "capsize": 1.5, "ecolor": INK})
        ax.grid(axis="x", visible=False)
        ax.set_xticks(range(5), ["default", *map(str, chunks[1:])])
        ax.set_xlabel("Chunk size (rows)")
        ax.set_ylabel("Time per pass (ms)")
        ax.set_title(f"{NAMES[key]} (4K, {int(df['threads'].max())} threads)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3)
    save(fig, "scheduling")


def fig_kernel_size(df: pd.DataFrame) -> None:
    filters = ["gauss3", "gauss9", "gauss15"]
    sizes = [3, 9, 15]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FULL, 2.9), layout="constrained")
    for key in ("cpp:seq", "python:numpy_2d", "python:numpy_sep", "cpp:omp_soa", "cpp:omp_sep",
                "python:numba_2d", "python:numba_sep"):
        base = key in BASELINES
        label, color = (SERIES.get(key) or BASELINES[key])[:2]
        ax1.plot(sizes, [ms(df, key, filter=f) for f in filters], label=label, color=color,
                 marker="." if base else SERIES[key][2], linestyle="--" if base else "-")
    ax1.set_yscale("log")
    ax1.set_xticks(sizes, [f"{k}×{k}" for k in sizes])
    ax1.set_xlabel("Gaussian kernel size")
    ax1.set_ylabel("Time per pass (ms, log scale)")
    ax1.set_title("Cost of larger kernels (1080p)")

    ax2.plot(sizes, [k / 2 for k in sizes], color=MUTED, linestyle="--", linewidth=1, label="Operation count, K/2")
    for two_d, sep, label, color, marker in (
        ("cpp:omp_soa", "cpp:omp_sep", "OpenMP + SIMD", "#008a17", "^"),
        ("python:numba_2d", "python:numba_sep", "Numba", "#6a4ce2", "X"),
        ("python:numpy_2d", "python:numpy_sep", "NumPy", "#777777", "."),
    ):
        ax2.plot(sizes, [ms(df, two_d, filter=f) / ms(df, sep, filter=f) for f in filters],
                 color=color, marker=marker, label=label)
    ax2.axhline(1, color=INK, linewidth=0.7)
    ax2.set_ylim(0, None)
    ax2.set_xticks(sizes, [f"{k}×{k}" for k in sizes])
    ax2.set_xlabel("Gaussian kernel size")
    ax2.set_ylabel("Time 2D / time separable")
    ax2.set_title("Gain of the separable version")
    fig.legend(*ax1.get_legend_handles_labels(), loc="outside lower left", ncol=2)
    fig.legend(*ax2.get_legend_handles_labels(), loc="outside lower right", ncol=1)
    save(fig, "kernel_size")


def fig_batch(df: pd.DataFrame) -> None:
    t_seq = float(df[df["mode"] == "seq"]["median_ms"].iloc[0])
    fig, ax = plt.subplots(figsize=(ONE_COL, 2.2), layout="constrained")
    for mode, label, color, style in (("mp", "multiprocessing", "#f2a600", "-D"), ("joblib", "Joblib", "#ec4647", "--o")):
        sub = df[df["mode"] == mode].sort_values("workers")
        ax.plot([1, *sub["workers"]], [1, *(t_seq / sub["median_ms"])], style, color=color, label=label,
                markerfacecolor="none" if mode == "joblib" else color, markersize=7 if mode == "joblib" else 4)
    ideal = np.array([1, 4])
    ax.plot(ideal, ideal, color=MUTED, linestyle="--", linewidth=1, label="Ideal")
    thread_axis(ax, [1, *sorted(df[df["mode"] == "mp"]["workers"])])
    ax.set_ylim(0, None)
    ax.set_xlabel("Processes")
    ax.set_ylabel("Speedup")
    ax.set_title(f"Batch of {int(df['n_images'].iloc[0])} PNG images, I/O included")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=1)
    save(fig, "batch")


def fig_filters() -> None:
    """Visual result of each filter on a detail of the 1080p image (needs scripts/validate.py)."""
    val = ROOT / "output" / "validation"
    items = [("Original", ROOT / "data" / "bench_1080p.png"), ("Sharpen 3×3", val / "cpp_seq_sharpen.png"),
             ("Box 3×3", val / "cpp_seq_box3.png"), ("Gaussian 9×9", val / "cpp_seq_gauss9.png"),
             ("Gaussian 15×15", val / "cpp_seq_gauss15.png")]
    if not all(p.exists() for _, p in items):
        print("  [SKIP] filters: run scripts/validate.py first")
        return
    fig, axes = plt.subplots(1, 5, figsize=(FULL, 1.6), layout="constrained")
    for ax, (label, path) in zip(axes, items):
        img = Image.open(path).convert("RGB")
        cx, cy, half = img.width // 2, img.height // 2, 90
        ax.imshow(img.crop((cx - half, cy - half, cx + half, cy + half)), interpolation="nearest")
        ax.set_title(label)
        ax.axis("off")
    save(fig, "filters")


def write_summary(data: dict[str, pd.DataFrame], simd: pd.DataFrame | None) -> None:
    lines = [
        "# Results: 9×9 Gaussian", "",
        "`Speedup` compares with the sequential version of the *same* algorithm, so it measures only the",
        "parallelization. `vs C++ seq` compares with the plain sequential 2D C++ loop, so it also includes SIMD",
        "and the separable algorithm. `e` is the Karp-Flatt serial fraction, (1/S - 1/p) / (1 - 1/p).",
    ]
    for res, df in data.items():
        t_cpp = ms(df, "cpp:seq", threads=1)
        lines += ["", f"## {res}", "",
                  "| Implementation | p | Median (ms) | Std (ms) | Mpx/s | Speedup | Efficiency | e | vs C++ seq |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for key in NAMES:
            base = SERIES[key][3] if key in SERIES else key
            for _, r in df[df["key"] == key].sort_values("threads").iterrows():
                p, s = int(r["threads"]), ms(df, base, threads=1) / r["ms"]
                e = f"{(1 / s - 1 / p) / (1 - 1 / p):.2f}" if p > 1 else ""
                mpx = r["width"] * r["height"] / 1e3 / r["ms"]
                lines.append(f"| {NAMES[key]} | {p} | {r['ms']:.2f} | {r['std']:.2f} | {mpx:.1f} | {s:.2f} | "
                             f"{100 * s / p:.0f}% | {e} | {t_cpp / r['ms']:.2f} |")
    if simd is not None:
        lines += ["", "## Effect of SIMD (1 thread)", "",
                  "| Image | Version | Without SIMD (ms) | With SIMD (ms) | Gain |", "|---|---|---:|---:|---:|"]
        for res, width in (("1080p", 1920), ("4K", 3840)):
            for mode in ("seq", "omp_soa", "omp_sep"):
                off, on = (ms(simd, f"{lang}:{mode}", width=width) for lang in ("cpp_nosimd", "cpp"))
                lines.append(f"| {res} | {NAMES['cpp:' + mode]} | {off:.2f} | {on:.2f} | {off / on:.2f} |")
    (RESULTS / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("  [OK] summary_table.md")


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    scaling = {"1080p": load("exp1_scaling_1080p.csv"), "4K": load("exp2_scaling_4k.csv")}
    scaling = {k: v for k, v in scaling.items() if v is not None}
    simd = load("exp6_simd_ablation.csv")
    if scaling:
        fig_speedup(scaling)
        fig_best_time(scaling)
        write_summary(scaling, simd)
    if "1080p" in scaling:
        fig_breakdown(scaling["1080p"], simd)
    for name, draw in (("exp3_scheduling_4k.csv", fig_scheduling), ("exp4_kernels_1080p.csv", fig_kernel_size),
                       ("exp5_batch_1080p.csv", fig_batch)):
        df = load(name)
        if df is not None:
            draw(df)
    fig_filters()


if __name__ == "__main__":
    main()
