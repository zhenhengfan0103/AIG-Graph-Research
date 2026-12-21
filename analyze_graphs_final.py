"""Canonical Step 0: Extract 27-AIG topology features & run 27x27 structure-response test."""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from dataset_tools.data import load_synthesis_statistics
from dataset_tools.prepare_data import load_design_graphs

OUT_DIR = Path("results_final")


def analyze_single_graph(
    design: str, graph: Dict[str, torch.Tensor], all_node_types: List[int]
) -> Dict[str, float | int | str]:
    node_type = graph["node_type"].numpy()
    ninv = graph["ninv"].numpy()
    edge_index = graph["edge_index"].numpy()
    edge_type = graph["edge_type"].numpy()

    num_nodes = int(node_type.shape[0])
    num_edges = int(edge_index.shape[1]) if edge_index.ndim == 2 else 0

    # Official convention (prepare_data.py):
    # edge_index[0] = receiving gate (dst), edge_index[1] = signal source (src)
    dst_nodes = edge_index[0].tolist() if num_edges else []
    src_nodes = edge_index[1].tolist() if num_edges else []
    inv_flags = edge_type.tolist() if num_edges else []

    adj: List[List[tuple[int, int]]] = [[] for _ in range(num_nodes)]
    indeg = [0] * num_nodes
    fanout = [0] * num_nodes

    for src, dst, is_inv in zip(src_nodes, dst_nodes, inv_flags):
        adj[src].append((dst, is_inv))
        fanout[src] += 1
        indeg[dst] += 1

    # Topological sort + longest-path DP (signal flow: PI -> AND -> PO)
    rem_indeg = indeg.copy()
    q = deque(i for i in range(num_nodes) if rem_indeg[i] == 0)
    topo_order: List[int] = []
    depth = [0] * num_nodes

    while q:
        u = q.popleft()
        topo_order.append(u)
        next_d = depth[u] + 1
        for v, _ in adj[u]:
            if next_d > depth[v]:
                depth[v] = next_d
            rem_indeg[v] -= 1
            if rem_indeg[v] == 0:
                q.append(v)

    if len(topo_order) != num_nodes:
        raise RuntimeError(f"{design}: not a valid DAG ({len(topo_order)}/{num_nodes} visited)")

    max_depth = max(depth) if num_nodes else 0

    # Exact average inverted-edge ratio across ALL maximum-length paths
    # (invariant to BFS/DFS tie-breaking; uses arbitrary-precision Python ints)
    on_crit = [False] * num_nodes
    for u in reversed(topo_order):
        if depth[u] == max_depth:
            on_crit[u] = True
        else:
            target_d = depth[u] + 1
            for v, _ in adj[u]:
                if depth[v] == target_d and on_crit[v]:
                    on_crit[u] = True
                    break

    ways = [0] * num_nodes
    inv_sum = [0] * num_nodes
    for u in topo_order:
        if not on_crit[u]:
            continue
        if depth[u] == 0:
            ways[u] = 1
        w_u = ways[u]
        if w_u == 0:
            continue
        inv_u = inv_sum[u]
        target_d = depth[u] + 1
        for v, is_inv in adj[u]:
            if on_crit[v] and depth[v] == target_d:
                ways[v] += w_u
                inv_sum[v] += inv_u + (w_u if is_inv else 0)

    total_ways = sum(ways[u] for u in range(num_nodes) if depth[u] == max_depth)
    total_inv = sum(inv_sum[u] for u in range(num_nodes) if depth[u] == max_depth)
    if total_ways > 0 and max_depth > 0:
        crit_path_inv_ratio = ((total_inv * 10**12) // (total_ways * max_depth)) / 1e12
    else:
        crit_path_inv_ratio = 0.0

    # Degree, driver fan-out (excluding PO sinks: node_type == 1), and local AND subgraph patterns
    indeg_arr = np.asarray(indeg, dtype=np.int64)
    fanout_arr = np.asarray(fanout, dtype=np.int64)
    po_mask = node_type == 1
    driver_fanout = fanout_arr[~po_mask] if (~po_mask).any() else fanout_arr

    and_mask = indeg_arr == 2
    and_count = int(and_mask.sum())
    and_ninv = ninv[and_mask]

    row: Dict[str, float | int | str] = {
        "design": design,
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "avg_deg": num_edges / max(num_nodes, 1),
        "max_indeg": int(indeg_arr.max()) if num_nodes else 0,
        "po_max_fanout_check": int(fanout_arr[po_mask].max()) if po_mask.any() else 0,
        "inv_edge_ratio": float((edge_type == 1).mean()) if num_edges else 0.0,
        "max_depth": int(max_depth),
        "norm_depth": float(max_depth / np.log2(max(num_nodes, 2))),
        "crit_path_inv_ratio": float(crit_path_inv_ratio),
        "max_fanout": int(fanout_arr.max()) if num_nodes else 0,
        "mean_fanout": float(driver_fanout.mean()) if driver_fanout.size else 0.0,
        "std_fanout": float(driver_fanout.std()) if driver_fanout.size else 0.0,
        "p95_fanout": float(np.percentile(driver_fanout, 95)) if driver_fanout.size else 0.0,
        "and_gate_count": and_count,
        "and_ninv0_ratio": float((and_ninv == 0).mean()) if and_count else 0.0,
        "and_ninv1_ratio": float((and_ninv == 1).mean()) if and_count else 0.0,
        "and_ninv2_ratio": float((and_ninv == 2).mean()) if and_count else 0.0,
    }
    for t in all_node_types:
        row[f"node_type_{t}_ratio"] = float((node_type == t).mean()) if num_nodes else 0.0

    return row


def run_structure_response_test(df: pd.DataFrame, n_perms: int = 2000, seed: int = 2026) -> dict:
    """27x27 Mantel-style permutation test: structural distance vs. synthesis response correlation."""
    stats = load_synthesis_statistics()
    gs = df.set_index("design").sort_index()
    designs = list(gs.index)

    # Normalized response vector (length 1500) per design
    resp_list = []
    for d in designs:
        arr = np.asarray(stats[d][0], dtype=np.float64)
        std = arr.std()
        resp_list.append((arr - arr.mean()) / (std if std > 0 else 1.0))
    resp_mat = np.asarray(resp_list)
    resp_corr = np.corrcoef(resp_mat)

    node_type_cols = sorted(c for c in gs.columns if c.startswith("node_type_"))
    feat_cols = [
        "avg_deg",
        "inv_edge_ratio",
        "max_depth",
        "crit_path_inv_ratio",
        "mean_fanout",
        "and_ninv0_ratio",
        "and_ninv1_ratio",
        "and_ninv2_ratio",
    ] + node_type_cols

    F = gs[feat_cols].copy()
    F["log_num_nodes"] = np.log(gs["num_nodes"].astype(float))
    F["log_max_fanout"] = np.log1p(gs["max_fanout"].astype(float))
    F_std = ((F - F.mean()) / F.std().replace(0, 1.0)).to_numpy(dtype=np.float64)

    dist = np.linalg.norm(F_std[:, None, :] - F_std[None, :, :], axis=2)
    iu = np.triu_indices(len(designs), 1)
    obs_rho = float(spearmanr(dist[iu], resp_corr[iu])[0])

    rng = np.random.RandomState(seed)
    null_rhos = np.empty(n_perms, dtype=np.float64)
    for k in range(n_perms):
        p = rng.permutation(len(designs))
        null_rhos[k] = float(spearmanr(dist[np.ix_(p, p)][iu], resp_corr[iu])[0])

    pval = float((np.sum(np.abs(null_rhos) >= abs(obs_rho)) + 1) / (n_perms + 1))

    # Nearest structural neighbor vs. nearest response neighbor
    neighbor_rows = []
    match_count = 0
    for i, d in enumerate(designs):
        d_order = np.argsort(dist[i])
        r_order = np.argsort(-resp_corr[i])
        struct_nn = designs[int(d_order[1])]
        resp_nn = designs[int(r_order[1])]
        is_match = struct_nn == resp_nn
        match_count += int(is_match)
        neighbor_rows.append(
            {
                "design": d,
                "struct_nearest": struct_nn,
                "struct_dist": float(dist[i, d_order[1]]),
                "resp_nearest": resp_nn,
                "resp_corr": float(resp_corr[i, r_order[1]]),
                "nn_match": is_match,
            }
        )
    pd.DataFrame(neighbor_rows).to_csv(OUT_DIR / "structure_response_neighbors.csv", index=False)

    summary = {
        "n_designs": len(designs),
        "n_pairs": int(len(iu[0])),
        "features_used": list(F.columns),
        "spearman_rho": obs_rho,
        "n_permutations": n_perms,
        "seed": seed,
        "two_sided_p_value": pval,
        "nearest_neighbor_matches": match_count,
    }
    (OUT_DIR / "structure_response_test.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    graphs = load_design_graphs()
    all_node_types = sorted(
        {int(v) for g in graphs.values() for v in torch.unique(g["node_type"]).tolist()}
    )

    total_edges = sum(int(g["edge_index"].size(1)) for g in graphs.values())
    total_inv_edges = sum(int((g["edge_type"] == 1).sum().item()) for g in graphs.values())

    rows = [
        analyze_single_graph(design, graphs[design], all_node_types)
        for design in sorted(graphs)
    ]
    df = pd.DataFrame(rows).sort_values("num_nodes", ascending=False).reset_index(drop=True)
    out_path = OUT_DIR / "graph_stats.csv"
    df.to_csv(out_path, index=False)

    print(f"[Step 0] Saved {len(df)} designs -> {out_path} ({time.perf_counter() - t0:.2f}s)", flush=True)
    print(f"Sanity check: max_indeg = {df['max_indeg'].max()} (expected <= 2), "
          f"PO max_fanout = {df['po_max_fanout_check'].max()} (expected 0)", flush=True)
    print(f"Global edge-weighted inv_edge_ratio = {total_inv_edges / total_edges:.4f} | "
          f"Per-design mean = {df['inv_edge_ratio'].mean():.4f}", flush=True)
    print(
        df[
            [
                "design",
                "num_nodes",
                "num_edges",
                "inv_edge_ratio",
                "max_depth",
                "crit_path_inv_ratio",
                "max_fanout",
                "mean_fanout",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        flush=True,
    )

    t1 = time.perf_counter()
    sr = run_structure_response_test(df)
    print(
        f"\n[27x27 Structure vs. Response Test] Spearman rho = {sr['spearman_rho']:.4f}, "
        f"p = {sr['two_sided_p_value']:.4f} (n_perms={sr['n_permutations']}, "
        f"NN matches={sr['nearest_neighbor_matches']}/{sr['n_designs']}, "
        f"{time.perf_counter() - t1:.2f}s)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())