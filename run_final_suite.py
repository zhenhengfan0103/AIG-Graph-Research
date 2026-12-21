"""Canonical Final Experiment Suite:
1. Unified Ablation Matrix (Ridge + Regularized HGB across count & order, official SEEDS)
2. Hyperparameter Impact Quantification (Colab Default vs. Regularized on identical features)
3. Graph-Feature Shuffling Placebo Controls:
   - Test-time-only derangement (zero refit cost; 100 perms, exact 9 derangements for set2 val)
   - Retrain derangement (default 20 perms; set1 shared mapping, set2 within-split mapping)
4. Post-hoc set2 Circuit-Level Graph-Only Permutation Sensitivity (16 graph features),
   Per-Design Breakdown & Metadata
"""
from __future__ import annotations

import argparse
import inspect
import itertools
import json
import platform
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset_tools.data import build_split, load_recipe_table, load_synthesis_statistics
from dataset_tools.metrics import mse
from dataset_tools.protocol import PROTOCOL_VERSION, SEEDS, SPLITS, VALIDATION_SEED

OUT_DIR = Path("results_final")
STATS_CSV = OUT_DIR / "graph_stats.csv"

SCALE_COLS = ["num_nodes", "num_edges", "avg_deg"]
SCALE_FREE_BASE_COLS = [
    "avg_deg",
    "inv_edge_ratio",
    "crit_path_inv_ratio",
    "and_ninv0_ratio",
    "and_ninv1_ratio",
    "and_ninv2_ratio",
]
FULL_TOPO_BASE_COLS = [
    "num_nodes",
    "num_edges",
    "avg_deg",
    "inv_edge_ratio",
    "max_depth",
    "crit_path_inv_ratio",
    "max_fanout",
    "mean_fanout",
    "std_fanout",
    "p95_fanout",
    "and_ninv0_ratio",
    "and_ninv1_ratio",
    "and_ninv2_ratio",
]

REG_HGB_PARAMS = dict(
    max_iter=300,
    learning_rate=0.06,
    max_leaf_nodes=31,
    min_samples_leaf=30,
    l2_regularization=1.0,
    early_stopping=False,
)


def make_reg_hgb(seed: int) -> HistGradientBoostingRegressor:
    params = dict(REG_HGB_PARAMS, random_state=seed)
    if "max_features" in inspect.signature(HistGradientBoostingRegressor).parameters:
        params["max_features"] = 0.8
    return HistGradientBoostingRegressor(**params)


def make_default_hgb(seed: int) -> HistGradientBoostingRegressor:
    """Exact sklearn default matching the Colab baseline."""
    return HistGradientBoostingRegressor(random_state=seed)


def make_ridge() -> object:
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def precompute_recipe_features(recipes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    num_recipes, recipe_len = recipes.shape
    counts = np.zeros((num_recipes, 7), dtype=np.float32)
    onehot = np.zeros((num_recipes, recipe_len * 7), dtype=np.float32)
    for op in range(7):
        counts[:, op] = (recipes == op).sum(axis=1) / float(recipe_len)
    for pos in range(recipe_len):
        onehot[np.arange(num_recipes), pos * 7 + recipes[:, pos]] = 1.0
    return counts, onehot


def sample_derangement(n: int, rng: np.random.RandomState) -> np.ndarray:
    if n < 2:
        raise ValueError(f"Derangement requires n >= 2, got {n}")
    ident = np.arange(n)
    while True:
        p = rng.permutation(n)
        if not np.any(p == ident):
            return p


def all_derangements(n: int) -> List[np.ndarray]:
    ident = np.arange(n)
    return [np.array(p, dtype=np.int64) for p in itertools.permutations(range(n)) if not np.any(p == ident)]


def build_derangement_map(
    split: str,
    num_designs: int,
    tr_d: np.ndarray,
    va_d: np.ndarray,
    te_d: np.ndarray,
    rng: np.random.RandomState,
) -> np.ndarray:
    """set1: one shared derangement across all 27 designs;
    set2: independent within-split derangements (train 14, val 4, test 9)."""
    if split == "set1":
        return sample_derangement(num_designs, rng)

    perm_map = np.arange(num_designs, dtype=np.int64)
    groups = [np.unique(tr_d), np.unique(va_d), np.unique(te_d)]
    seen = set()
    for g in groups:
        for idx in g.tolist():
            if idx in seen:
                raise RuntimeError("Expected disjoint train/val/test designs in set2")
            seen.add(idx)
        perm_map[g] = g[sample_derangement(len(g), rng)]
    return perm_map


def summarize_dist(real_val: float, dist_vals: np.ndarray) -> dict:
    arr = np.asarray(dist_vals, dtype=np.float64)
    pct_better_or_eq = float(np.mean(arr <= real_val))
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    if real_val < arr.min():
        position = "better_than_all_shuffles"
    elif real_val < q25:
        position = "better_than_iqr"
    elif real_val <= q75:
        position = "within_iqr"
    elif real_val <= arr.max():
        position = "worse_than_iqr"
    else:
        position = "worse_than_all_shuffles"
    return {
        "real_mse": float(real_val),
        "n_perms": int(arr.size),
        "perm_mean": float(arr.mean()),
        "perm_std": float(arr.std()),
        "perm_min": float(arr.min()),
        "perm_q25": float(q25),
        "perm_median": float(med),
        "perm_q75": float(q75),
        "perm_max": float(arr.max()),
        "frac_perm_le_real": pct_better_or_eq,
        "position_vs_dist": position,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-perms", type=int, default=20, help="Retrain derangement count per split (default: 20)")
    parser.add_argument("--n-test-perms", type=int, default=100, help="Test-time-only derangement count (default: 100)")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    if not STATS_CSV.exists():
        raise FileNotFoundError(f"{STATS_CSV} not found. Run analyze_graphs_final.py first.")

    graph_df = pd.read_csv(STATS_CSV).set_index("design")
    node_type_cols = sorted(c for c in graph_df.columns if c.startswith("node_type_"))

    scale_cols = SCALE_COLS
    sf_cols = SCALE_FREE_BASE_COLS + node_type_cols
    sfd_cols = sf_cols + ["norm_depth"]
    full_topo_cols = FULL_TOPO_BASE_COLS + node_type_cols

    stats = load_synthesis_statistics()
    recipes = load_recipe_table().numpy()
    recipe_counts, recipe_onehot = precompute_recipe_features(recipes)

    ablation_rows: List[Dict] = []
    hp_rows: List[Dict] = []
    shuffle_run_rows: List[Dict] = []
    shuffle_summary_rows: List[Dict] = []
    per_design_rows: List[Dict] = []
    timings: Dict[str, float] = {}

    split_cache: Dict[str, dict] = {}
    trained_m2_topo: Dict[str, Dict[int, HistGradientBoostingRegressor]] = {s: {} for s in SPLITS}

    # =========================================================================
    # PHASE 1: Unified Main Ablation Matrix (Ridge + Regularized HGB)
    # =========================================================================
    t_p1 = time.perf_counter()
    print("=== PHASE 1: Unified Main Ablation Matrix (SEEDS=(1,2,3)) ===", flush=True)

    for split in SPLITS:
        data = build_split(split, stats)
        designs = data.designs
        n_designs = len(designs)
        tr_d, tr_s, tr_y = data.train_design.numpy(), data.train_syn.numpy(), data.train_y.numpy()
        va_d, va_s, va_y = data.val_design.numpy(), data.val_syn.numpy(), data.val_y.numpy()
        te_d, te_s, te_y = data.test_design.numpy(), data.test_syn.numpy(), data.test_y.numpy()

        mats = {
            "scale": graph_df.loc[designs, scale_cols].to_numpy(dtype=np.float32),
            "sf": graph_df.loc[designs, sf_cols].to_numpy(dtype=np.float32),
            "sfd": graph_df.loc[designs, sfd_cols].to_numpy(dtype=np.float32),
            "topo": graph_df.loc[designs, full_topo_cols].to_numpy(dtype=np.float32),
            "id": np.eye(n_designs, dtype=np.float32),
        }

        def build_X(
            seq_mode: str,
            graph_key: str | None,
            d_idx: np.ndarray,
            s_idx: np.ndarray,
            _mats: Dict[str, np.ndarray] = mats,
        ) -> np.ndarray:
            parts = [recipe_counts[s_idx]]
            if seq_mode == "order":
                parts.append(recipe_onehot[s_idx])
            if graph_key is not None:
                parts.append(_mats[graph_key][d_idx])
            return np.hstack(parts)

        split_cache[split] = dict(
            designs=designs, n_designs=n_designs,
            tr=(tr_d, tr_s, tr_y), va=(va_d, va_s, va_y), te=(te_d, te_s, te_y),
            mats=mats, build_X=build_X,
        )

        configs: List[Tuple[str, str, str, str | None]] = [
            ("M0-mean", "const", "none", None),
            ("Ridge-count", "ridge", "count", None),
            ("Ridge-count+topo", "ridge", "count", "topo"),
            ("Ridge-order", "ridge", "order", None),
            ("Ridge-order+topo", "ridge", "order", "topo"),
            ("M1-count", "hgb_reg", "count", None),
            ("M1-scale", "hgb_reg", "count", "scale"),
            ("M1-sf", "hgb_reg", "count", "sf"),
            ("M1-sf+ndepth", "hgb_reg", "count", "sfd"),
            ("M1-topo", "hgb_reg", "count", "topo"),
            ("M2-order", "hgb_reg", "order", None),
            ("M2-scale", "hgb_reg", "order", "scale"),
            ("M2-sf", "hgb_reg", "order", "sf"),
            ("M2-topo", "hgb_reg", "order", "topo"),
        ]
        if split == "set1":
            configs.insert(10, ("M1-id", "hgb_reg", "count", "id"))
            configs.insert(12, ("M2-id", "hgb_reg", "order", "id"))

        print(f"\n--- Split: {split} (train={len(tr_y)}, val={len(va_y)}, test={len(te_y)}) ---", flush=True)
        for name, family, seq_mode, graph_key in configs:
            t_cfg = time.perf_counter()
            if family == "const":
                mean_val = float(tr_y.mean())
                val_pred = np.full_like(va_y, mean_val, dtype=np.float64)
                test_pred = np.full_like(te_y, mean_val, dtype=np.float64)
                for seed in SEEDS:
                    ablation_rows.append(dict(
                        split=split, model=name, family=family, seed=seed,
                        val_mse=mse(val_pred, va_y), test_mse=mse(test_pred, te_y),
                        test_mae=float(np.mean(np.abs(test_pred - te_y))),
                    ))
            else:
                X_tr = build_X(seq_mode, graph_key, tr_d, tr_s)
                X_va = build_X(seq_mode, graph_key, va_d, va_s)
                X_te = build_X(seq_mode, graph_key, te_d, te_s)
                for seed in SEEDS:
                    reg = make_ridge() if family == "ridge" else make_reg_hgb(seed)
                    reg.fit(X_tr, tr_y)
                    val_pred = reg.predict(X_va)
                    test_pred = reg.predict(X_te)

                    if name == "M2-topo":
                        trained_m2_topo[split][seed] = reg

                    ablation_rows.append(dict(
                        split=split, model=name, family=family, seed=seed,
                        val_mse=mse(val_pred, va_y), test_mse=mse(test_pred, te_y),
                        test_mae=float(np.mean(np.abs(test_pred - te_y))),
                    ))

                    if split == "set2" and name in ("M1-count", "M1-sf", "M1-sf+ndepth", "M1-topo", "M2-order", "M2-scale", "M2-topo"):
                        for d_idx in np.unique(te_d):
                            mask = te_d == d_idx
                            per_design_rows.append(dict(
                                split=split, model=name, seed=seed, design=designs[int(d_idx)],
                                mse=mse(test_pred[mask], te_y[mask]),
                                mae=float(np.mean(np.abs(test_pred[mask] - te_y[mask]))),
                            ))

            sub = [r for r in ablation_rows if r["split"] == split and r["model"] == name]
            print(
                f"  {name:<18s} | val={np.mean([r['val_mse'] for r in sub]):.4f} ± {np.std([r['val_mse'] for r in sub]):.4f} | "
                f"test={np.mean([r['test_mse'] for r in sub]):.4f} ± {np.std([r['test_mse'] for r in sub]):.4f} | "
                f"MAE={np.mean([r['test_mae'] for r in sub]):.4f} ({time.perf_counter() - t_cfg:.1f}s)",
                flush=True,
            )

    timings["phase1_ablation_sec"] = round(time.perf_counter() - t_p1, 2)
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(OUT_DIR / "ablation_seeds.csv", index=False)

    summary_df = (
        ablation_df.groupby(["split", "model", "family"], sort=False)
        .agg(
            val_mse_mean=("val_mse", "mean"),
            val_mse_std=("val_mse", "std"),
            test_mse_mean=("test_mse", "mean"),
            test_mse_std=("test_mse", "std"),
            test_mae_mean=("test_mae", "mean"),
            test_mae_std=("test_mae", "std"),
        )
        .reset_index()
    )
    summary_df.to_csv(OUT_DIR / "ablation_summary.csv", index=False)

    # =========================================================================
    # PHASE 2: Hyperparameter Impact Quantification (Default vs. Regularized)
    # =========================================================================
    t_p2 = time.perf_counter()
    print("\n=== PHASE 2: Hyperparameter Impact (Colab Default vs. Regularized) ===", flush=True)
    hp_targets = [
        ("M1-count", "count", None),
        ("M1-topo", "count", "topo"),
        ("M2-order", "order", None),
        ("M2-topo", "order", "topo"),
    ]
    for split in SPLITS:
        sc = split_cache[split]
        tr_d, tr_s, tr_y = sc["tr"]
        va_d, va_s, va_y = sc["va"]
        te_d, te_s, te_y = sc["te"]
        build_X = sc["build_X"]

        for name, seq_mode, graph_key in hp_targets:
            X_tr = build_X(seq_mode, graph_key, tr_d, tr_s)
            X_va = build_X(seq_mode, graph_key, va_d, va_s)
            X_te = build_X(seq_mode, graph_key, te_d, te_s)

            def_val, def_test = [], []
            for seed in SEEDS:
                reg = make_default_hgb(seed)
                reg.fit(X_tr, tr_y)
                def_val.append(mse(reg.predict(X_va), va_y))
                def_test.append(mse(reg.predict(X_te), te_y))

            reg_sub = ablation_df[(ablation_df["split"] == split) & (ablation_df["model"] == name)]
            row = dict(
                split=split,
                model=name,
                default_val_mse=float(np.mean(def_val)),
                default_test_mse=float(np.mean(def_test)),
                default_test_std=float(np.std(def_test)),
                reg_val_mse=float(reg_sub["val_mse"].mean()),
                reg_test_mse=float(reg_sub["test_mse"].mean()),
                reg_test_std=float(reg_sub["test_mse"].std()),
                delta_reg_minus_default_test=float(reg_sub["test_mse"].mean() - np.mean(def_test)),
            )
            hp_rows.append(row)
            print(
                f"  {split} {name:<10s} | default_test={row['default_test_mse']:.4f} | "
                f"reg_test={row['reg_test_mse']:.4f} | delta(reg-def)={row['delta_reg_minus_default_test']:+.4f}",
                flush=True,
            )

    timings["phase2_hyperparam_sec"] = round(time.perf_counter() - t_p2, 2)
    pd.DataFrame(hp_rows).to_csv(OUT_DIR / "hyperparam_comparison.csv", index=False)

    # =========================================================================
    # PHASE 3A: Test-Time-Only Shuffling (Zero Refit Cost, M2-topo)
    # =========================================================================
    t_p3a = time.perf_counter()
    print(f"\n=== PHASE 3A: Test-Time-Only Graph Shuffling (M2-topo, n={args.n_test_perms}) ===", flush=True)
    rng_tt = np.random.RandomState(VALIDATION_SEED)

    for split in SPLITS:
        sc = split_cache[split]
        n_designs = sc["n_designs"]
        va_d, va_s, va_y = sc["va"]
        te_d, te_s, te_y = sc["te"]
        build_X = sc["build_X"]

        real_sub = ablation_df[(ablation_df["split"] == split) & (ablation_df["model"] == "M2-topo")]
        real_val_mse = float(real_sub["val_mse"].mean())
        real_test_mse = float(real_sub["test_mse"].mean())

        val_unique = np.unique(va_d)
        if split == "set2":
            val_derangs = all_derangements(len(val_unique))  # exact 9 derangements for 4 designs
        else:
            val_derangs = [sample_derangement(len(val_unique), rng_tt) for _ in range(args.n_test_perms)]

        val_perm_mses = []
        for p_idx, d_perm in enumerate(val_derangs):
            pmap = np.arange(n_designs, dtype=np.int64)
            pmap[val_unique] = val_unique[d_perm]
            X_va_shuf = build_X("order", "topo", pmap[va_d], va_s)
            seed_mses = [mse(trained_m2_topo[split][s].predict(X_va_shuf), va_y) for s in SEEDS]
            m_val = float(np.mean(seed_mses))
            val_perm_mses.append(m_val)
            shuffle_run_rows.append(dict(split=split, mode="test_time_only", target="val", perm_id=p_idx, mse=m_val))

        s_val = summarize_dist(real_val_mse, np.asarray(val_perm_mses))
        shuffle_summary_rows.append(dict(split=split, mode="test_time_only", target="val", **s_val))

        test_unique = np.unique(te_d)
        test_perm_mses = []
        for p_idx in range(args.n_test_perms):
            pmap = np.arange(n_designs, dtype=np.int64)
            pmap[test_unique] = test_unique[sample_derangement(len(test_unique), rng_tt)]
            X_te_shuf = build_X("order", "topo", pmap[te_d], te_s)
            seed_mses = [mse(trained_m2_topo[split][s].predict(X_te_shuf), te_y) for s in SEEDS]
            m_test = float(np.mean(seed_mses))
            test_perm_mses.append(m_test)
            shuffle_run_rows.append(dict(split=split, mode="test_time_only", target="test", perm_id=p_idx, mse=m_test))

        s_test = summarize_dist(real_test_mse, np.asarray(test_perm_mses))
        shuffle_summary_rows.append(dict(split=split, mode="test_time_only", target="test", **s_test))

        print(
            f"  {split} val  (n={s_val['n_perms']:3d}) | real={s_val['real_mse']:.4f} vs "
            f"shuf med={s_val['perm_median']:.4f} [min={s_val['perm_min']:.4f}, max={s_val['perm_max']:.4f}] -> {s_val['position_vs_dist']}",
            flush=True,
        )
        print(
            f"  {split} test (n={s_test['n_perms']:3d}) | real={s_test['real_mse']:.4f} vs "
            f"shuf med={s_test['perm_median']:.4f} [min={s_test['perm_min']:.4f}, max={s_test['perm_max']:.4f}] -> {s_test['position_vs_dist']}",
            flush=True,
        )

    timings["phase3a_test_shuffle_sec"] = round(time.perf_counter() - t_p3a, 2)

    # =========================================================================
    # PHASE 3B: Retrain Shuffling Placebo Control (M2-topo, n_perms derangements)
    # =========================================================================
    t_p3b = time.perf_counter()
    print(f"\n=== PHASE 3B: Retrain Graph Shuffling Placebo (M2-topo, n={args.n_perms}, model_seed={SEEDS[0]}) ===", flush=True)
    rng_rt = np.random.RandomState(VALIDATION_SEED + 1)

    for split in SPLITS:
        sc = split_cache[split]
        n_designs = sc["n_designs"]
        tr_d, tr_s, tr_y = sc["tr"]
        va_d, va_s, va_y = sc["va"]
        te_d, te_s, te_y = sc["te"]
        build_X = sc["build_X"]

        real_seed1 = ablation_df[
            (ablation_df["split"] == split) & (ablation_df["model"] == "M2-topo") & (ablation_df["seed"] == SEEDS[0])
        ].iloc[0]

        val_mses, test_mses = [], []
        t_split_rt = time.perf_counter()
        for p_idx in range(args.n_perms):
            t_one = time.perf_counter()
            pmap = build_derangement_map(split, n_designs, tr_d, va_d, te_d, rng_rt)
            X_tr_p = build_X("order", "topo", pmap[tr_d], tr_s)
            X_va_p = build_X("order", "topo", pmap[va_d], va_s)
            X_te_p = build_X("order", "topo", pmap[te_d], te_s)

            reg = make_reg_hgb(SEEDS[0])
            reg.fit(X_tr_p, tr_y)
            mv = mse(reg.predict(X_va_p), va_y)
            mt = mse(reg.predict(X_te_p), te_y)
            val_mses.append(mv)
            test_mses.append(mt)
            shuffle_run_rows.append(dict(split=split, mode="retrain_placebo", target="val", perm_id=p_idx, mse=mv))
            shuffle_run_rows.append(dict(split=split, mode="retrain_placebo", target="test", perm_id=p_idx, mse=mt))

            if p_idx == 0:
                dt = time.perf_counter() - t_one
                print(f"  [{split}] 1st retrain perm took {dt:.2f}s (est. ~{dt * args.n_perms:.0f}s for {args.n_perms} perms)", flush=True)

        s_val = summarize_dist(float(real_seed1["val_mse"]), np.asarray(val_mses))
        s_test = summarize_dist(float(real_seed1["test_mse"]), np.asarray(test_mses))
        shuffle_summary_rows.append(dict(split=split, mode="retrain_placebo", target="val", **s_val))
        shuffle_summary_rows.append(dict(split=split, mode="retrain_placebo", target="test", **s_test))

        print(
            f"  {split} val  (n={args.n_perms}, {time.perf_counter() - t_split_rt:.1f}s) | "
            f"real(s1)={s_val['real_mse']:.4f} vs shuf med={s_val['perm_median']:.4f} "
            f"[IQR={s_val['perm_q25']:.4f}-{s_val['perm_q75']:.4f}, min={s_val['perm_min']:.4f}, max={s_val['perm_max']:.4f}] "
            f"-> {s_val['position_vs_dist']}",
            flush=True,
        )
        print(
            f"  {split} test (n={args.n_perms}) | "
            f"real(s1)={s_test['real_mse']:.4f} vs shuf med={s_test['perm_median']:.4f} "
            f"[IQR={s_test['perm_q25']:.4f}-{s_test['perm_q75']:.4f}, min={s_test['perm_min']:.4f}, max={s_test['perm_max']:.4f}] "
            f"-> {s_test['position_vs_dist']}",
            flush=True,
        )

    timings["phase3b_retrain_shuffle_sec"] = round(time.perf_counter() - t_p3b, 2)
    pd.DataFrame(shuffle_run_rows).to_csv(OUT_DIR / "shuffle_runs.csv", index=False)
    pd.DataFrame(shuffle_summary_rows).to_csv(OUT_DIR / "shuffle_summary.csv", index=False)

    # =========================================================================
    # PHASE 4: Post-hoc Graph-Only Circuit-Level Permutation Sensitivity (16 features)
    # =========================================================================
    t_p4 = time.perf_counter()
    print(
        f"\n=== PHASE 4: Post-hoc set2 Circuit-Level Permutation Sensitivity ({len(full_topo_cols)} features) ===",
        flush=True,
    )
    sc2 = split_cache["set2"]
    te_d2, te_s2, te_y2 = sc2["te"]
    X_te2 = sc2["build_X"]("order", "topo", te_d2, te_s2)
    seq_dim = recipe_counts.shape[1] + recipe_onehot.shape[1]

    test_unique, te_inv = np.unique(te_d2, return_inverse=True)
    topo_mat = sc2["mats"]["topo"]
    n_repeats = 20
    imp_by_seed = []

    for seed in SEEDS:
        reg = trained_m2_topo["set2"][seed]
        base_mse = mse(reg.predict(X_te2), te_y2)
        rng = np.random.RandomState(42 + seed)
        X_work = X_te2.copy()
        seed_imps = []
        for j in range(len(full_topo_cols)):
            col_idx = seq_dim + j
            orig_col = X_te2[:, col_idx].copy()
            design_vals = topo_mat[test_unique, j]
            deltas = []
            for _ in range(n_repeats):
                perm_vals = design_vals[sample_derangement(len(test_unique), rng)]
                X_work[:, col_idx] = perm_vals[te_inv]
                # Matches sklearn neg_mean_squared_error: perm_mse - base_mse
                deltas.append(mse(reg.predict(X_work), te_y2) - base_mse)
            X_work[:, col_idx] = orig_col
            seed_imps.append(float(np.mean(deltas)))
        imp_by_seed.append(seed_imps)

    imp_arr = np.asarray(imp_by_seed)
    imp_df = pd.DataFrame({
        "feature": full_topo_cols,
        "importance_mean": imp_arr.mean(axis=0),
        "importance_std": imp_arr.std(axis=0),
        "is_graph_feature": True,
    }).sort_values("importance_mean", ascending=False)
    imp_df.to_csv(OUT_DIR / "set2_perm_importance.csv", index=False)

    print("  [Circuit-Level Graph Feature Sensitivity on set2 Test (3-seed mean ± std, post-hoc only)]", flush=True)
    print(
        imp_df[["feature", "importance_mean", "importance_std"]]
        .to_string(index=False, float_format=lambda x: f"{x:+.5f}"),
        flush=True,
    )

    pd_df = (
        pd.DataFrame(per_design_rows)
        .groupby(["design", "model"], as_index=False)["mse"]
        .mean()
        .pivot(index="design", columns="model", values="mse")
        .reset_index()
        .merge(
            graph_df.reset_index()[["design", "num_nodes", "inv_edge_ratio", "max_depth", "crit_path_inv_ratio", "max_fanout"]],
            on="design", how="left",
        )
        .sort_values("M1-count", ascending=False)
    )
    pd_df["delta_M2topo_minus_M1count"] = pd_df["M2-topo"] - pd_df["M1-count"]
    pd_df["delta_M1sf_minus_M1count"] = pd_df["M1-sf"] - pd_df["M1-count"]
    pd_df.to_csv(OUT_DIR / "set2_design_comparison.csv", index=False)

    print("\n  [set2 Per-Design Test MSE Comparison (3-seed mean)]", flush=True)
    cols_show = ["design", "M1-count", "M2-order", "M1-sf", "M1-topo", "M2-topo", "delta_M2topo_minus_M1count", "num_nodes", "inv_edge_ratio", "max_depth"]
    print(pd_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:.4f}"), flush=True)

    timings["phase4_posthoc_sec"] = round(time.perf_counter() - t_p4, 2)
    timings["total_sec"] = round(time.perf_counter() - t_all, 2)

    metadata = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "protocol_version": PROTOCOL_VERSION,
        "validation_seed": VALIDATION_SEED,
        "seeds": list(SEEDS),
        "splits": list(SPLITS),
        "retrain_permutations": args.n_perms,
        "test_time_permutations": args.n_test_perms,
        "perm_importance_scope": (
            f"graph_features_only_circuit_level_derangement "
            f"({len(full_topo_cols)} features, {n_repeats} repeats x {len(SEEDS)} seeds)"
        ),
        "reg_hgb_params": dict(REG_HGB_PARAMS, max_features=0.8),
        "feature_sets": {
            "scale": scale_cols,
            "scale_free": sf_cols,
            "scale_free_plus_ndepth": sfd_cols,
            "full_topo": full_topo_cols,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "timings_sec": timings,
    }
    (OUT_DIR / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[DONE] All canonical outputs saved to {OUT_DIR}/ (total {timings['total_sec']:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())