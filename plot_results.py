"""Generate 5 publication-grade figures directly from results_final/."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

IN_DIR = Path("results_final")
FIG_DIR = IN_DIR / "figures"

SET2_VAL = {"iir", "pci", "simple_spi", "ss_pcm"}
SET2_TEST = {
    "aes_secworks", "aes_xcrypt", "bp_be", "ethernet",
    "jpeg", "picosoc", "tinyRocket", "vga_lcd", "wb_conmax",
}

# Clean flat palette (white canvas, pale accents, no heavy borders)
C_BLUE = "#2563EB"
C_NAVY = "#1E3A8A"
C_TEAL = "#0D9488"
C_AMBER = "#D97706"
C_CORAL = "#DC2626"
C_SLATE = "#64748B"
C_LIGHT_GRAY = "#E2E8F0"
C_PALE_BG = "#F8FAFC"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#E2E8F0",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def plot_fig1_scale_gap(gs: pd.DataFrame) -> None:
    df = gs.copy()
    df["set2_role"] = df["design"].apply(
        lambda d: "set2 Test (9)" if d in SET2_TEST else ("set2 Val (4)" if d in SET2_VAL else "set2 Train (14)")
    )

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    clean_spines(ax)

    role_style = {
        "set2 Train (14)": (C_BLUE, "o", 72),
        "set2 Val (4)": (C_TEAL, "s", 78),
        "set2 Test (9)": (C_CORAL, "^", 92),
    }

    # Shade OOD scale region
    max_train = df.loc[df["set2_role"] != "set2 Test (9)", "num_nodes"].max()
    min_test = df.loc[df["set2_role"] == "set2 Test (9)", "num_nodes"].min()
    boundary = np.sqrt(max_train * min_test)
    ax.axvspan(boundary, 220000, color="#FEF2F2", alpha=0.55, zorder=0)
    ax.axvline(boundary, color=C_CORAL, linestyle="--", linewidth=1.3, alpha=0.85)
    ax.text(
        boundary * 1.85, 0.475,
        f"Scale Shift Boundary\nTrain/Val <= {max_train:,}\nTest >= {min_test:,}",
        color="#991B1B", fontsize=9, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFFFFF", edgecolor="#FECACA", lw=0.8),
    )

    for role, (color, marker, size) in role_style.items():
        sub = df[df["set2_role"] == role]
        ax.scatter(
            sub["num_nodes"], sub["inv_edge_ratio"],
            c=color, marker=marker, s=size, alpha=0.92,
            edgecolors="#FFFFFF", linewidths=0.8, label=role, zorder=3,
        )

    annotations = {
        "vga_lcd": (0, 10),
        "jpeg": (-14, 10),
        "bp_be": (-28, 8),
        "wb_conmax": (8, -4),
        "aes_xcrypt": (8, -4),
        "aes": (-8, -15),
        "fpu": (-22, 9),
        "spi": (8, 3),
        "ss_pcm": (8, -4),
    }
    for name, (dx, dy) in annotations.items():
        row = df[df["design"] == name].iloc[0]
        label_txt = f"{name} (depth=819)" if name == "fpu" else name
        ax.annotate(
            label_txt,
            xy=(row["num_nodes"], row["inv_edge_ratio"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            color="#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7) if abs(dx) > 10 or abs(dy) > 10 else None,
        )

    ax.set_xscale("log")
    ax.set_xlim(420, 210000)
    ax.set_ylim(0.32, 0.68)
    ax.set_xlabel("Number of Nodes (log scale)")
    ax.set_ylabel("Whole-Graph Inverted-Edge Ratio")
    ax.set_title("27 AIG Circuits: Structural Scale Shift in set2 & Inverted-Edge Distribution")
    ax.legend(loc="lower left", frameon=True)
    fig.savefig(FIG_DIR / "fig1_scale_inversion_gap.png")
    plt.close(fig)


def plot_fig2_crit_path(gs: pd.DataFrame) -> None:
    df = gs.sort_values("crit_path_inv_ratio", ascending=True).reset_index(drop=True)
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(8.8, 7.6))
    clean_spines(ax)

    for i, row in df.iterrows():
        higher = row["crit_path_inv_ratio"] >= row["inv_edge_ratio"]
        line_c = "#93C5FD" if higher else "#CBD5E1"
        ax.plot(
            [row["inv_edge_ratio"], row["crit_path_inv_ratio"]], [i, i],
            color=line_c, linewidth=2.2, zorder=2,
        )

    ax.scatter(df["inv_edge_ratio"], y, color=C_SLATE, s=46, label="Whole-Graph Inverted-Edge Ratio", zorder=3)
    ax.scatter(df["crit_path_inv_ratio"], y, color=C_BLUE, s=54, label="Exact Mean Across All Longest Paths", zorder=4)

    n_higher = int((df["crit_path_inv_ratio"] > df["inv_edge_ratio"]).sum())
    ax.set_yticks(y)
    ax.set_yticklabels(df["design"], fontsize=8.8)
    ax.set_xlim(0.30, 1.00)
    ax.set_xlabel("Inverted-Edge Ratio")
    ax.set_title(f"Inverted-Edge Ratios on Longest Paths vs. Entire Graphs ({n_higher}/27 Higher)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.4)
    fig.savefig(FIG_DIR / "fig2_critical_path_inversion.png")
    plt.close(fig)


def plot_fig3_ablation(ab: pd.DataFrame) -> None:
    order_set1 = [
        "M0-mean", "Ridge-count", "Ridge-order+topo",
        "M1-count", "M1-scale", "M1-id", "M1-topo",
        "M2-order", "M2-scale", "M2-id", "M2-sf", "M2-topo",
    ]
    order_set2 = [
        "M0-mean", "Ridge-count", "Ridge-order+topo",
        "M1-count", "M1-scale", "M1-sf", "M1-topo",
        "M2-order", "M2-scale", "M2-sf", "M2-topo",
    ]

    s1 = ab[ab["split"] == "set1"].set_index("model").loc[order_set1].reset_index()
    s2 = ab[ab["split"] == "set2"].set_index("model").loc[order_set2].reset_index()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8))

    # Left: set1 Test MSE
    clean_spines(ax1)
    y1 = np.arange(len(s1))
    colors1 = [
        C_SLATE if m.startswith(("M0", "Ridge"))
        else (C_TEAL if m in ("M1-count", "M2-order")
              else (C_AMBER if "id" in m else C_BLUE))
        for m in s1["model"]
    ]
    bars1 = ax1.barh(
        y1, s1["test_mse_mean"], xerr=s1["test_mse_std"],
        color=colors1, height=0.66, capsize=2.5, error_kw={"elinewidth": 1.0, "ecolor": "#334155"},
    )
    ax1.invert_yaxis()
    ax1.set_yticks(y1)
    ax1.set_yticklabels(s1["model"], fontsize=9.2)
    ax1.set_xlim(0, 1.15)
    ax1.set_xlabel("Test MSE (3-Seed Mean ± Std, Lower is Better)")
    ax1.set_title("set1: Known Circuits, Unseen Recipes")
    for b, val in zip(bars1, s1["test_mse_mean"]):
        ax1.text(val + 0.015, b.get_y() + b.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.5)

    # Right: set2 Val vs Test MSE
    clean_spines(ax2)
    y2 = np.arange(len(s2))
    h = 0.36
    b_val = ax2.barh(
        y2 - h / 2, s2["val_mse_mean"], xerr=s2["val_mse_std"], height=h,
        color="#93C5FD", label="set2 Val (4 in-scale circuits)", capsize=2,
        error_kw={"elinewidth": 0.9, "ecolor": "#475569"},
    )
    b_test = ax2.barh(
        y2 + h / 2, s2["test_mse_mean"], xerr=s2["test_mse_std"], height=h,
        color=C_CORAL, alpha=0.88, label="set2 Test (9 larger OOD circuits)", capsize=2,
        error_kw={"elinewidth": 0.9, "ecolor": "#475569"},
    )
    ax2.axvline(
        float(s2.loc[s2["model"] == "M1-count", "test_mse_mean"].iloc[0]),
        color=C_TEAL, linestyle="--", linewidth=1.2, label="M1-count Test Baseline (0.6632)",
    )
    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels(s2["model"], fontsize=9.2)
    ax2.set_xlim(0, 1.18)
    ax2.set_xlabel("MSE (3-Seed Mean ± Std, Lower is Better)")
    ax2.set_title("set2: Unseen Circuits (Val vs. Larger Test)")
    for b, val in zip(b_test, s2["test_mse_mean"]):
        ax2.text(val + 0.014, b.get_y() + b.get_height() / 2, f"{val:.4f}", va="center", fontsize=8.0, color="#991B1B")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.14),
        ncol=2,
        fontsize=8.5,
    )

    fig.suptitle("Unified Ablation Comparison Across Sequence & Graph Feature Sets", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_ablation_overview.png")
    plt.close(fig)


def plot_fig4_shuffle_placebo(shuf_runs: pd.DataFrame, shuf_sum: pd.DataFrame) -> None:
    panels = [
        ("set1", "test_time_only", "test", "A. set1 Test — Test-Time Shuffle (n=100)"),
        ("set1", "retrain_placebo", "test", "B. set1 Test — Retrain Derangement (n=20)"),
        ("set2", "test_time_only", "test", "C. set2 Test — Test-Time Shuffle (n=100)"),
        ("set2", "retrain_placebo", "test", "D. set2 Test — Retrain Derangement (n=20)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6))
    rng = np.random.RandomState(7)

    for ax, (sp, mode, tgt, title) in zip(axes.flat, panels):
        clean_spines(ax)
        vals = shuf_runs[
            (shuf_runs["split"] == sp) & (shuf_runs["mode"] == mode) & (shuf_runs["target"] == tgt)
        ]["mse"].to_numpy()
        srow = shuf_sum[
            (shuf_sum["split"] == sp) & (shuf_sum["mode"] == mode) & (shuf_sum["target"] == tgt)
        ].iloc[0]
        real_val = float(srow["real_mse"])
        frac_le = float(srow["frac_perm_le_real"])

        ax.boxplot(
            vals, vert=False, widths=0.35, positions=[0],
            patch_artist=True,
            boxprops=dict(facecolor="#DBEAFE", edgecolor=C_BLUE, linewidth=1.2),
            medianprops=dict(color=C_NAVY, linewidth=1.8),
            whiskerprops=dict(color=C_SLATE, linewidth=1.1),
            capprops=dict(color=C_SLATE, linewidth=1.1),
            flierprops=dict(marker="o", markersize=3, markerfacecolor=C_SLATE, markeredgecolor="none", alpha=0.5),
        )
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(vals, jitter - 0.32, s=16, color=C_BLUE, alpha=0.55, edgecolors="none", label="Shuffled runs")

        ax.axvline(real_val, color=C_CORAL, linewidth=2.0, linestyle="-", zorder=5, label=f"Real M2-topo ({real_val:.4f})")
        ax.scatter([real_val], [0], color=C_CORAL, s=75, zorder=6, edgecolors="#FFFFFF", linewidths=0.8)

        # Annotate interpretation compactly
        note = (
            f"Real = {real_val:.4f}\n"
            f"Shuffle med = {float(srow['perm_median']):.4f}\n"
            f"Shuffles <= Real: {frac_le * 100:.0f}%"
        )
        ax.text(
            0.97, 0.94, note, transform=ax.transAxes,
            ha="right", va="top", fontsize=8.8,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=C_PALE_BG, edgecolor=C_LIGHT_GRAY, lw=0.9),
        )
        ax.set_yticks([])
        ax.set_ylim(-0.62, 0.55)
        ax.set_xlabel("Test MSE")
        ax.set_title(title, fontsize=10.8)
        ax.legend(loc="lower left", fontsize=8.2)

    fig.suptitle("Graph-Feature Shuffling Placebo Controls (M2-topo)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_shuffle_placebo_distributions.png")
    plt.close(fig)


def plot_fig5_set2_attribution(design_df: pd.DataFrame, imp_df: pd.DataFrame) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Per-design MSE breakdown on set2 Test
    clean_spines(ax1)
    df = design_df.sort_values("M2-topo", ascending=False).reset_index(drop=True)
    y = np.arange(len(df))
    h = 0.26

    ax1.barh(y - h, df["M1-count"], height=h, color=C_TEAL, label="M1-count (sequence only)")
    ax1.barh(y, df["M2-order"], height=h, color="#60A5FA", label="M2-order (sequence order)")
    ax1.barh(y + h, df["M2-topo"], height=h, color=C_CORAL, alpha=0.88, label="M2-topo (order + full topo)")
    ax1.axvline(1.0, color=C_SLATE, linestyle="--", linewidth=1.1, label="M0-mean (1.00)")

    ylabels = [
        f"{r['design']}  (inv={r['inv_edge_ratio']:.2f}, d={int(r['max_depth'])})"
        for _, r in df.iterrows()
    ]
    ax1.invert_yaxis()
    ax1.set_yticks(y)
    ax1.set_yticklabels(ylabels, fontsize=8.8)
    ax1.set_xlim(0, 1.48)
    ax1.set_xlabel("set2 Test MSE (3-Seed Mean)")
    ax1.set_title("set2 Per-Design Breakdown (9 Unseen Large Circuits)")
    ax1.legend(loc="lower right", fontsize=8.3)

    # Right: Post-hoc Graph Feature Permutation Importance
    clean_spines(ax2)
    imp = imp_df.sort_values("importance_mean", ascending=False).reset_index(drop=True)
    y2 = np.arange(len(imp))
    bar_colors = [
        C_BLUE if v > 1e-6 else (C_CORAL if v < -1e-6 else C_SLATE)
        for v in imp["importance_mean"]
    ]
    ax2.barh(
        y2, imp["importance_mean"], xerr=imp["importance_std"],
        color=bar_colors, height=0.66, capsize=2.2,
        error_kw={"elinewidth": 0.9, "ecolor": "#334155"},
    )
    ax2.axvline(0.0, color="#334155", linewidth=1.0)
    ax2.invert_yaxis()
    ax2.set_yticks(y2)
    ax2.set_yticklabels(imp["feature"], fontsize=8.8)
    ax2.set_xlabel("MSE Increase (Circuit-Level Shuffle, 3-Seed Mean ± Std)")
    ax2.set_title("set2 Test Graph Feature Permutation Importance")

    # Highlight OOD zero-saturation features
    zero_idx = imp.index[imp["feature"].isin(["num_nodes", "num_edges"])].tolist()
    if zero_idx:
        mid_z = float(np.mean(zero_idx))
        ax2.annotate(
            "OOD Saturated (= 0.000)",
            xy=(0.0, mid_z), xytext=(0.0055, mid_z),
            fontsize=8.3, color="#475569", va="center",
            arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8),
        )

    fig.suptitle("set2 Error Attribution: Circuit Outliers & Feature-Level Diagnostics", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_set2_error_attribution.png")
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    apply_style()

    gs = pd.read_csv(IN_DIR / "graph_stats.csv")
    ab = pd.read_csv(IN_DIR / "ablation_summary.csv")
    shuf_runs = pd.read_csv(IN_DIR / "shuffle_runs.csv")
    shuf_sum = pd.read_csv(IN_DIR / "shuffle_summary.csv")
    design_df = pd.read_csv(IN_DIR / "set2_design_comparison.csv")
    imp_df = pd.read_csv(IN_DIR / "set2_perm_importance.csv")

    plot_fig1_scale_gap(gs)
    plot_fig2_crit_path(gs)
    plot_fig3_ablation(ab)
    plot_fig4_shuffle_placebo(shuf_runs, shuf_sum)
    plot_fig5_set2_attribution(design_df, imp_df)

    print(f"[DONE] Saved 5 figures to {FIG_DIR}/:")
    for p in sorted(FIG_DIR.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())