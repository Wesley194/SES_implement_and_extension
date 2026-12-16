"""Unified analysis tool for SOP, MOP, and SOP-vs-MOP cross-comparison.

Features:
- Fast O(N log N) 2D Pareto Front & Hypervolume computation
- Paired Wilcoxon signed-rank test & Win Rate (per (prompt, seed) pair)
- CSV exports (summary, per-run details with k_idx & image_path, pairwise Wilcoxon)
- Automatic per-prompt visual gallery comparing SOP and MOP Knee/Endpoint images
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.stats import wilcoxon


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s)[:60].strip("_")


def write_csv(path: str, fieldnames: Sequence[str], rows: List[dict]) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_records(dirs: Sequence[str]) -> List[dict]:
    records = []
    for d in dirs:
        pattern = os.path.join(d, "records", "*.json")
        for fp in sorted(glob.glob(pattern)):
            with open(fp, "r", encoding="utf-8") as f:
                rec = json.load(f)
            rec["_source_dir"] = d
            rec["_label"] = f"{rec['run_tag']} [opt:{'+'.join(rec['opt_rewards'])}]"
            records.append(rec)
    return records


def filter_methods(records: List[dict], methods: Sequence[str]) -> List[dict]:
    if not methods:
        return records
    allowed = set(methods)
    return [r for r in records if r["run_tag"] in allowed or r["_label"] in allowed]


def paired_wilcoxon_stats(
    vals_a: Dict[Tuple[str, int], float],
    vals_b: Dict[Tuple[str, int], float],
) -> Dict[str, object]:
    """Compute paired diff, win rate, and two-sided Wilcoxon signed-rank p-value (A vs B)."""
    common_keys = sorted(set(vals_a.keys()) & set(vals_b.keys()))
    n = len(common_keys)
    if n == 0:
        return {
            "n": 0,
            "mean_diff": np.nan,
            "win_rate": np.nan,
            "tie_rate": np.nan,
            "p_value": np.nan,
            "sig": "N/A",
        }

    a = np.array([vals_a[k] for k in common_keys], dtype=np.float64)
    b = np.array([vals_b[k] for k in common_keys], dtype=np.float64)
    diff = a - b

    wins = int(np.sum(diff > 1e-12))
    ties = int(np.sum(np.abs(diff) <= 1e-12))
    win_rate = 100.0 * wins / n
    tie_rate = 100.0 * ties / n
    mean_diff = float(diff.mean())

    if np.all(np.abs(diff) <= 1e-12):
        p_val = 1.0
    else:
        try:
            _, p_val = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
            p_val = float(p_val)
        except ValueError:
            p_val = 1.0

    if p_val < 0.001:
        sig = "***"
    elif p_val < 0.01:
        sig = "**"
    elif p_val < 0.05:
        sig = "*"
    else:
        sig = "ns"

    return {
        "n": n,
        "mean_diff": mean_diff,
        "win_rate": win_rate,
        "tie_rate": tie_rate,
        "p_value": p_val,
        "sig": sig,
    }


def resolve_baseline(method_list: List[str], requested: Optional[str]) -> Optional[str]:
    if requested:
        if requested in method_list:
            return requested
        print(f"[Warn] Requested --baseline '{requested}' not in methods {method_list}; falling back.")
    bon_key = next((m for m in method_list if m.startswith("bon")), None)
    return bon_key if bon_key is not None else (method_list[0] if method_list else None)


def build_pairwise_rows(
    method_list: List[str],
    lookup_by_method: Dict[str, Dict[Tuple[str, int], float]],
) -> List[dict]:
    rows = []
    for i, m_a in enumerate(method_list):
        for j, m_b in enumerate(method_list):
            if i == j:
                continue
            st = paired_wilcoxon_stats(lookup_by_method[m_a], lookup_by_method[m_b])
            rows.append(
                {
                    "method_a": m_a,
                    "method_b": m_b,
                    "paired_n": st["n"],
                    "mean_diff_a_minus_b": f"{st['mean_diff']:.6f}" if st["n"] else "",
                    "win_rate_a_pct": f"{st['win_rate']:.2f}" if st["n"] else "",
                    "tie_rate_pct": f"{st['tie_rate']:.2f}" if st["n"] else "",
                    "wilcoxon_p": f"{st['p_value']:.6g}" if st["n"] else "",
                    "sig": st["sig"],
                }
            )
    return rows


def get_pareto_front(pts: np.ndarray) -> np.ndarray:
    """Fast Pareto Front (Front 0) extraction for maximization, sorted by col 0 ascending."""
    if len(pts) == 0:
        return pts

    if pts.shape[1] == 2:
        order = np.lexsort((-pts[:, 1], -pts[:, 0]))
        p = pts[order]
        cum_y = np.maximum.accumulate(p[:, 1])
        keep = np.empty(len(p), dtype=bool)
        keep[0] = True
        keep[1:] = p[1:, 1] > cum_y[:-1]
        return p[keep][::-1]

    is_nd = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        if not is_nd[i]:
            continue
        if np.any(np.all(pts >= pts[i], axis=1) & np.any(pts > pts[i], axis=1)):
            is_nd[i] = False
    pf = pts[is_nd]
    return pf[np.argsort(pf[:, 0])]


def compute_hypervolume(pts: np.ndarray, ref: np.ndarray, mc_samples: int = 20000) -> float:
    """Fast Hypervolume for maximization with reference point `ref` (pts shape: (K, M))."""
    if len(pts) == 0:
        return 0.0
    valid = pts[np.all(pts > ref[None, :], axis=1)]
    if len(valid) == 0:
        return 0.0

    m = valid.shape[1]
    if m == 2:
        order = np.lexsort((-valid[:, 1], -valid[:, 0]))
        xs = valid[order, 0]
        ys = valid[order, 1]
        cum_y = np.maximum.accumulate(ys)
        prev_y = np.empty_like(cum_y)
        prev_y[0] = ref[1]
        prev_y[1:] = cum_y[:-1]
        dy = np.maximum(0.0, cum_y - prev_y)
        return float(np.sum((xs - ref[0]) * dy))

    pf = get_pareto_front(valid)
    upper = np.maximum(pf.max(axis=0), ref + 1e-6)
    rng = np.random.default_rng(12345)
    samples = rng.uniform(ref, upper, size=(mc_samples, m))
    dominated = np.zeros(mc_samples, dtype=bool)
    for pt in pf:
        dominated |= np.all(pt[None, :] >= samples, axis=1)
    return float(dominated.mean() * np.prod(upper - ref))


def compute_prompt_bounds(
    records: List[dict], rewards: Sequence[str]
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Global min/max per prompt across all compared methods for fair HV normalization."""
    by_prompt: Dict[str, List[np.ndarray]] = defaultdict(list)
    for r in records:
        arr = np.array(
            [[step["scores"][rw] for rw in rewards] for step in r["nre_scores"]],
            dtype=np.float64,
        )
        by_prompt[r["prompt"]].append(arr)

    bounds = {}
    for p, chunks in by_prompt.items():
        all_pts = np.vstack(chunks)
        lo = all_pts.min(axis=0)
        hi = all_pts.max(axis=0)
        span = np.where(hi - lo < 1e-9, 1.0, hi - lo)
        bounds[p] = (lo, span)
    return bounds


def normalize_pts(pts: np.ndarray, lo: np.ndarray, span: np.ndarray, margin: float = 0.05) -> np.ndarray:
    """Map [lo, lo + span] to [margin, 1.0] so ref=(0, ..., 0) strictly dominates nothing."""
    return margin + (1.0 - margin) * ((pts - lo[None, :]) / span[None, :])


def find_knee_point_idx(pf_pts: np.ndarray, lo: np.ndarray, span: np.ndarray) -> int:
    """Knee point = Pareto point closest to ideal (1, ..., 1) in normalized space."""
    norm = normalize_pts(pf_pts, lo, span)
    dists = np.linalg.norm(1.0 - norm, axis=1)
    return int(np.argmin(dists))


# =====================================================================
# Mode 1: SOP Analysis
# =====================================================================
def analyze_sop(
    records: List[dict],
    metric: str,
    methods: Sequence[str],
    out_dir: str,
    baseline: Optional[str] = None,
):
    recs = [r for r in filter_methods(records, methods) if metric in r["eval_rewards"]]
    if not recs:
        print(f"[SOP] No records found with metric='{metric}'.")
        return

    grouped = defaultdict(list)
    lookup: Dict[str, Dict[Tuple[str, int], float]] = defaultdict(dict)
    per_run_rows = []

    for r in recs:
        scores = np.array([st["scores"][metric] for st in r["nre_scores"]], dtype=np.float64)
        best_curve = np.maximum.accumulate(scores)
        key = r["run_tag"]
        final_val = float(best_curve[-1])

        grouped[key].append((r["prompt"], r["seed"], best_curve))
        lookup[key][(r["prompt"], int(r["seed"]))] = final_val
        per_run_rows.append(
            {
                "method": key,
                "prompt": r["prompt"],
                "seed": int(r["seed"]),
                "nre": len(scores),
                f"final_best_{metric}": f"{final_val:.6f}",
            }
        )

    method_list = sorted(grouped.keys())
    base_key = resolve_baseline(method_list, baseline)

    print(f"\n=== [SOP Summary | metric={metric.upper()} | baseline={base_key}] ===")
    print(
        f"{'Method':24s} | {'Runs':>4s} | {'Final Best (mean ± std)':>24s} | "
        f"{'Win%':>6s} | {'Wilcoxon p':>11s} | {'Sig':>3s}"
    )
    print("-" * 88)

    summary_rows = []
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for m in method_list:
        entries = grouped[m]
        finals = np.array([c[-1] for _, _, c in entries])
        mean_v, std_v = float(finals.mean()), float(finals.std())
        med_v = float(np.median(finals))

        if base_key and m != base_key:
            st = paired_wilcoxon_stats(lookup[m], lookup[base_key])
            win_str = f"{st['win_rate']:5.1f}%" if st["n"] else "  N/A"
            p_str = f"{st['p_value']:.4e}" if st["n"] else "N/A"
            sig_str = st["sig"]
        else:
            st = {"win_rate": np.nan, "p_value": np.nan, "sig": "---", "n": 0}
            win_str, p_str, sig_str = "  ---", "        ---", "---"

        print(
            f"{m:24s} | {len(finals):4d} | {mean_v:10.3f} ± {std_v:<10.3f} | "
            f"{win_str:>6s} | {p_str:>11s} | {sig_str:>3s}"
        )

        summary_rows.append(
            {
                "method": m,
                "runs": len(finals),
                "mean": f"{mean_v:.6f}",
                "std": f"{std_v:.6f}",
                "median": f"{med_v:.6f}",
                "baseline": base_key or "",
                "win_rate_vs_base_pct": f"{st['win_rate']:.2f}" if st["n"] else "",
                "wilcoxon_p_vs_base": f"{st['p_value']:.6g}" if st["n"] else "",
                "sig_vs_base": st["sig"] if st["n"] else "",
            }
        )

        min_len = min(len(c) for _, _, c in entries)
        mat = np.stack([c[:min_len] for _, _, c in entries], axis=0)
        xs = np.arange(1, min_len + 1)
        mean_c, std_c = mat.mean(axis=0), mat.std(axis=0)
        ax.plot(xs, mean_c, linewidth=2, label=f"{m} ({mean_c[-1]:.2f})")
        ax.fill_between(xs, mean_c - std_c, mean_c + std_c, alpha=0.15)

    ax.set_xlabel("NRE")
    ax.set_ylabel(f"Best {metric.upper()}")
    ax.set_title(f"SOP Convergence ({metric.upper()})")
    ax.legend()
    ax.grid(alpha=0.3)
    out_png = os.path.join(out_dir, f"sop_convergence_{metric}.png")
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)

    sum_csv = os.path.join(out_dir, f"sop_summary_{metric}.csv")
    run_csv = os.path.join(out_dir, f"sop_per_run_{metric}.csv")
    pw_csv = os.path.join(out_dir, f"sop_pairwise_wilcoxon_{metric}.csv")

    write_csv(sum_csv, list(summary_rows[0].keys()), summary_rows)
    write_csv(run_csv, list(per_run_rows[0].keys()), per_run_rows)
    pw_rows = build_pairwise_rows(method_list, lookup)
    if pw_rows:
        write_csv(pw_csv, list(pw_rows[0].keys()), pw_rows)

    print(f"\nSaved SOP plot: {out_png}")
    print(f"Saved CSVs: {sum_csv}, {run_csv}, {pw_csv}")


# =====================================================================
# Mode 2: MOP Analysis (Hypervolume & Pareto Fronts)
# =====================================================================
def analyze_mop(
    records: List[dict],
    rewards: Sequence[str],
    methods: Sequence[str],
    out_dir: str,
    baseline: Optional[str] = None,
):
    recs = [
        r for r in filter_methods(records, methods)
        if all(rw in r["eval_rewards"] for rw in rewards)
    ]
    if not recs:
        print(f"[MOP] No records found containing rewards={rewards}.")
        return

    bounds = compute_prompt_bounds(recs, rewards)
    ref = np.zeros(len(rewards), dtype=np.float64)

    grouped_hv = defaultdict(list)
    grouped_pf_size = defaultdict(list)
    lookup_hv: Dict[str, Dict[Tuple[str, int], float]] = defaultdict(dict)
    by_prompt = defaultdict(lambda: defaultdict(list))
    per_run_rows = []

    for r in recs:
        p = r["prompt"]
        lo, span = bounds[p]
        raw_pts = np.array(
            [[st["scores"][rw] for rw in rewards] for st in r["nre_scores"]],
            dtype=np.float64,
        )
        norm_pts = normalize_pts(raw_pts, lo, span)

        stride = 1 if len(rewards) == 2 else max(1, len(norm_pts) // 20)
        hv_xs, hv_ys = [], []
        for t in range(stride, len(norm_pts) + 1, stride):
            hv_xs.append(t)
            hv_ys.append(compute_hypervolume(norm_pts[:t], ref))
        if hv_xs[-1] != len(norm_pts):
            hv_xs.append(len(norm_pts))
            hv_ys.append(compute_hypervolume(norm_pts, ref))

        pf_raw = get_pareto_front(raw_pts)
        final_hv = float(hv_ys[-1])

        key = r["run_tag"]
        grouped_hv[key].append((p, r["seed"], np.array(hv_xs), np.array(hv_ys)))
        grouped_pf_size[key].append(len(pf_raw))
        lookup_hv[key][(p, int(r["seed"]))] = final_hv
        by_prompt[p][key].append((raw_pts, pf_raw))

        per_run_rows.append(
            {
                "method": key,
                "prompt": p,
                "seed": int(r["seed"]),
                "nre": len(raw_pts),
                "final_hv": f"{final_hv:.6f}",
                "pf_size": len(pf_raw),
            }
        )

    method_list = sorted(grouped_hv.keys())
    base_key = resolve_baseline(method_list, baseline)
    r_tag = "_".join(rewards)

    print(f"\n=== [MOP Summary | rewards={list(rewards)} | baseline={base_key}] ===")
    print(
        f"{'Method':24s} | {'Runs':>4s} | {'Final HV (mean ± std)':>22s} | {'Avg|PF|':>7s} | "
        f"{'Win%':>6s} | {'Wilcoxon p':>11s} | {'Sig':>3s}"
    )
    print("-" * 96)

    summary_rows = []
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for m in method_list:
        entries = grouped_hv[m]
        finals = np.array([ys[-1] for _, _, _, ys in entries])
        mean_hv_f, std_hv_f = float(finals.mean()), float(finals.std())
        med_hv_f = float(np.median(finals))
        avg_pf = float(np.mean(grouped_pf_size[m]))

        if base_key and m != base_key:
            st = paired_wilcoxon_stats(lookup_hv[m], lookup_hv[base_key])
            win_str = f"{st['win_rate']:5.1f}%" if st["n"] else "  N/A"
            p_str = f"{st['p_value']:.4e}" if st["n"] else "N/A"
            sig_str = st["sig"]
        else:
            st = {"win_rate": np.nan, "p_value": np.nan, "sig": "---", "n": 0}
            win_str, p_str, sig_str = "  ---", "        ---", "---"

        print(
            f"{m:24s} | {len(finals):4d} | {mean_hv_f:9.4f} ± {std_hv_f:<9.4f} | {avg_pf:7.1f} | "
            f"{win_str:>6s} | {p_str:>11s} | {sig_str:>3s}"
        )

        summary_rows.append(
            {
                "method": m,
                "runs": len(finals),
                "hv_mean": f"{mean_hv_f:.6f}",
                "hv_std": f"{std_hv_f:.6f}",
                "hv_median": f"{med_hv_f:.6f}",
                "avg_pf_size": f"{avg_pf:.2f}",
                "baseline": base_key or "",
                "win_rate_vs_base_pct": f"{st['win_rate']:.2f}" if st["n"] else "",
                "wilcoxon_p_vs_base": f"{st['p_value']:.6g}" if st["n"] else "",
                "sig_vs_base": st["sig"] if st["n"] else "",
            }
        )

        min_len = min(len(ys) for _, _, _, ys in entries)
        xs = entries[0][2][:min_len]
        mat = np.stack([ys[:min_len] for _, _, _, ys in entries], axis=0)
        mean_hv, std_hv = mat.mean(axis=0), mat.std(axis=0)
        ax.plot(xs, mean_hv, linewidth=2, label=f"{m} (HV={mean_hv[-1]:.3f})")
        ax.fill_between(xs, mean_hv - std_hv, mean_hv + std_hv, alpha=0.15)

    ax.set_xlabel("NRE")
    ax.set_ylabel("Normalized Hypervolume")
    ax.set_title(f"MOP Hypervolume Convergence ({' vs '.join(r.upper() for r in rewards)})")
    ax.legend()
    ax.grid(alpha=0.3)
    hv_png = os.path.join(out_dir, f"mop_hv_{r_tag}.png")
    fig.savefig(hv_png, dpi=140, bbox_inches="tight")
    plt.close(fig)

    palette = plt.cm.tab10.colors
    for p, m_dict in by_prompt.items():
        fig, ax = plt.subplots(figsize=(6.5, 5.2))
        for idx, m in enumerate(sorted(m_dict.keys())):
            c = palette[idx % len(palette)]
            all_raw = np.vstack([raw for raw, _ in m_dict[m]])
            pf = get_pareto_front(all_raw)
            ax.scatter(all_raw[:, 0], all_raw[:, 1], color=c, alpha=0.12, s=14)
            ax.plot(pf[:, 0], pf[:, 1], color=c, marker="*", markersize=9, linewidth=2, label=f"{m} (|PF|={len(pf)})")
        ax.set_xlabel(rewards[0].upper())
        ax.set_ylabel(rewards[1].upper())
        ax.set_title(f"MOP Pareto Fronts: {p[:48]}", fontsize=10)
        ax.legend()
        ax.grid(alpha=0.3)
        pf_png = os.path.join(out_dir, f"mop_pf_{safe_name(p)}.png")
        fig.savefig(pf_png, dpi=140, bbox_inches="tight")
        plt.close(fig)

    sum_csv = os.path.join(out_dir, f"mop_summary_{r_tag}.csv")
    run_csv = os.path.join(out_dir, f"mop_per_run_{r_tag}.csv")
    pw_csv = os.path.join(out_dir, f"mop_pairwise_wilcoxon_{r_tag}.csv")

    write_csv(sum_csv, list(summary_rows[0].keys()), summary_rows)
    write_csv(run_csv, list(per_run_rows[0].keys()), per_run_rows)
    pw_rows = build_pairwise_rows(method_list, lookup_hv)
    if pw_rows:
        write_csv(pw_csv, list(pw_rows[0].keys()), pw_rows)

    print(f"\nSaved HV curve: {hv_png} + {len(by_prompt)} per-prompt PF plots")
    print(f"Saved CSVs: {sum_csv}, {run_csv}, {pw_csv}")


# =====================================================================
# Mode 3: Compare MOP vs. SOP(s) in Shared Objective Space
# =====================================================================
def analyze_compare(records: List[dict], rewards: Sequence[str], methods: Sequence[str], out_dir: str):
    if len(rewards) < 2:
        raise ValueError("--mode compare requires at least 2 rewards in --rewards, e.g. --rewards clip aesthetic")

    recs = [
        r for r in filter_methods(records, methods)
        if all(rw in r["eval_rewards"] for rw in rewards)
    ]
    if not recs:
        print(f"[Compare] No records contain all eval_rewards={rewards}.")
        return

    bounds = compute_prompt_bounds(recs, rewards)
    r0, r1 = rewards[0], rewards[1]

    sop_groups = defaultdict(list)
    mop_groups = defaultdict(list)
    per_run_rows = []

    for r in recs:
        p = r["prompt"]
        lo, span = bounds[p]
        label = r["_label"]
        is_mo = len(r["opt_rewards"]) >= 2
        stem = f"{safe_name(r['run_tag'])}__{safe_name(p)}__s{int(r['seed'])}"
        img_root = os.path.join(r["_source_dir"], "images")

        # Keep original selected_indices order so k_idx matches saved _k{k:02d}.png files
        sel_pts_raw = np.array(
            [[r["nre_scores"][idx]["scores"][rw] for rw in rewards] for idx in r["selected_indices"]],
            dtype=np.float64,
        )

        if is_mo:
            k_knee = find_knee_point_idx(sel_pts_raw, lo, span)
            k_max0 = int(np.argmax(sel_pts_raw[:, 0]))
            k_max1 = int(np.argmax(sel_pts_raw[:, 1]))

            order = np.argsort(sel_pts_raw[:, 0])
            sel_pts = sel_pts_raw[order]
            sel_norm = normalize_pts(sel_pts, lo, span)
            knee_pt = sel_pts_raw[k_knee]
            knee_norm = normalize_pts(knee_pt[None, :], lo, span)[0]
            mop_groups[label].append((p, sel_pts, sel_norm, knee_pt, knee_norm))

            for tag, k_orig in [("MOP-Knee", k_knee), (f"MOP-Max-{r0}", k_max0), (f"MOP-Max-{r1}", k_max1)]:
                pt = sel_pts_raw[k_orig]
                per_run_rows.append(
                    {
                        "group": label,
                        "type": tag,
                        "prompt": p,
                        "seed": int(r["seed"]),
                        "k_idx": k_orig,
                        r0: f"{pt[0]:.6f}",
                        r1: f"{pt[1]:.6f}",
                        "image_path": os.path.join(img_root, f"{stem}_k{k_orig:02d}.png"),
                    }
                )
        else:
            sel_norm = normalize_pts(sel_pts_raw, lo, span)
            sop_groups[label].append((p, sel_pts_raw[0], sel_norm[0]))
            per_run_rows.append(
                {
                    "group": label,
                    "type": "SOP",
                    "prompt": p,
                    "seed": int(r["seed"]),
                    "k_idx": 0,
                    r0: f"{sel_pts_raw[0, 0]:.6f}",
                    r1: f"{sel_pts_raw[0, 1]:.6f}",
                    "image_path": os.path.join(img_root, f"{stem}_k00.png"),
                }
            )

    print(f"\n=== [Compare: MOP vs. SOP | axes=({r0.upper()}, {r1.upper()})] ===")
    print(f"{'Group':38s} | {'Type':>18s} | {r0.upper() + ' (mean±std)':>18s} | {r1.upper() + ' (mean±std)':>18s}")
    print("-" * 102)

    summary_rows = []

    def log_summary(group_name: str, row_type: str, pts: np.ndarray, display_name: Optional[str] = None):
        shown = display_name if display_name is not None else group_name
        print(
            f"{shown:38s} | {row_type:>18s} | "
            f"{pts[:,0].mean():7.2f} ± {pts[:,0].std():<7.2f} | "
            f"{pts[:,1].mean():7.2f} ± {pts[:,1].std():<7.2f}"
        )
        summary_rows.append(
            {
                "group": group_name,
                "type": row_type,
                "runs": len(pts),
                f"{r0}_mean": f"{pts[:,0].mean():.6f}",
                f"{r0}_std": f"{pts[:,0].std():.6f}",
                f"{r1}_mean": f"{pts[:,1].mean():.6f}",
                f"{r1}_std": f"{pts[:,1].std():.6f}",
            }
        )

    for lbl in sorted(sop_groups.keys()):
        pts = np.stack([v for _, v, _ in sop_groups[lbl]], axis=0)
        log_summary(lbl, "SOP", pts)

    for lbl in sorted(mop_groups.keys()):
        knees = np.stack([k for _, _, _, k, _ in mop_groups[lbl]], axis=0)
        max0 = np.stack([pf[np.argmax(pf[:, 0])] for _, pf, _, _, _ in mop_groups[lbl]], axis=0)
        max1 = np.stack([pf[np.argmax(pf[:, 1])] for _, pf, _, _, _ in mop_groups[lbl]], axis=0)
        log_summary(lbl, "MOP-Knee", knees)
        log_summary(lbl, f"MOP-Max-{r0}", max0, display_name=f"  └─ max-{r0}")
        log_summary(lbl, f"MOP-Max-{r1}", max1, display_name=f"  └─ max-{r1}")

    # Plot 1: Per-prompt 2D Comparison
    prompts = sorted(bounds.keys())
    sop_markers = ["s", "^", "D", "P", "X", "v"]
    palette = plt.cm.tab10.colors

    for p in prompts:
        fig, ax = plt.subplots(figsize=(7.0, 5.5))
        c_idx = 0

        for lbl in sorted(mop_groups.keys()):
            p_entries = [pf for pr, pf, _, _, _ in mop_groups[lbl] if pr == p]
            if not p_entries:
                continue
            c = palette[c_idx % len(palette)]
            c_idx += 1
            pooled = np.vstack(p_entries)
            pf = get_pareto_front(pooled)
            ax.plot(pf[:, 0], pf[:, 1], color=c, marker="*", markersize=10, linewidth=2.2, label=lbl)

            lo, span = bounds[p]
            k_i = find_knee_point_idx(pf, lo, span)
            ax.scatter(
                [pf[k_i, 0]], [pf[k_i, 1]],
                facecolors="none", edgecolors="black", s=180, linewidths=1.8, zorder=6,
            )

        for m_idx, lbl in enumerate(sorted(sop_groups.keys())):
            p_pts = np.array([v for pr, v, _ in sop_groups[lbl] if pr == p])
            if len(p_pts) == 0:
                continue
            c = palette[c_idx % len(palette)]
            c_idx += 1
            mk = sop_markers[m_idx % len(sop_markers)]
            ax.errorbar(
                p_pts[:, 0].mean(),
                p_pts[:, 1].mean(),
                xerr=p_pts[:, 0].std() if len(p_pts) > 1 else None,
                yerr=p_pts[:, 1].std() if len(p_pts) > 1 else None,
                fmt=mk,
                color=c,
                markersize=9,
                capsize=4,
                linewidth=1.5,
                label=lbl,
                zorder=5,
            )

        ax.set_xlabel(r0.upper())
        ax.set_ylabel(r1.upper())
        ax.set_title(f"MOP vs. SOP: {p[:48]}\n(Circled star = MOP Knee Point)", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        out_png = os.path.join(out_dir, f"compare_{safe_name(p)}.png")
        fig.savefig(out_png, dpi=140, bbox_inches="tight")
        plt.close(fig)

    # Plot 2: Normalized Summary across all prompts & seeds
    fig, ax = plt.subplots(figsize=(7.0, 5.5))
    c_idx = 0
    for lbl in sorted(mop_groups.keys()):
        c = palette[c_idx % len(palette)]
        c_idx += 1
        all_norm_pf = np.vstack([pf_n for _, _, pf_n, _, _ in mop_groups[lbl]])
        pf_n = get_pareto_front(all_norm_pf)
        ax.scatter(all_norm_pf[:, 0], all_norm_pf[:, 1], color=c, alpha=0.18, s=18)
        ax.plot(pf_n[:, 0], pf_n[:, 1], color=c, marker="*", markersize=9, linewidth=2, label=f"{lbl} (pooled PF)")

        knees_n = np.stack([kn for _, _, _, _, kn in mop_groups[lbl]], axis=0)
        ax.errorbar(
            knees_n[:, 0].mean(), knees_n[:, 1].mean(),
            xerr=knees_n[:, 0].std(), yerr=knees_n[:, 1].std(),
            fmt="o", color=c, markeredgecolor="black", markersize=9, capsize=4,
            label=f"{lbl} (Knee mean±std)", zorder=6,
        )

    for m_idx, lbl in enumerate(sorted(sop_groups.keys())):
        c = palette[c_idx % len(palette)]
        c_idx += 1
        mk = sop_markers[m_idx % len(sop_markers)]
        pts_n = np.stack([vn for _, _, vn in sop_groups[lbl]], axis=0)
        ax.errorbar(
            pts_n[:, 0].mean(), pts_n[:, 1].mean(),
            xerr=pts_n[:, 0].std(), yerr=pts_n[:, 1].std(),
            fmt=mk, color=c, markersize=9, capsize=4, linewidth=1.6,
            label=lbl, zorder=5,
        )

    ax.set_xlabel(f"Normalized {r0.upper()}")
    ax.set_ylabel(f"Normalized {r1.upper()}")
    ax.set_title(f"Global Normalized Comparison: MOP vs. SOP ({len(prompts)} prompts)", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    sum_png = os.path.join(out_dir, f"compare_normalized_{r0}_{r1}.png")
    fig.savefig(sum_png, dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Save CSVs
    sum_csv = os.path.join(out_dir, f"compare_summary_{r0}_{r1}.csv")
    run_csv = os.path.join(out_dir, f"compare_per_run_{r0}_{r1}.csv")
    write_csv(sum_csv, list(summary_rows[0].keys()), summary_rows)
    write_csv(run_csv, list(per_run_rows[0].keys()), per_run_rows)

    # Plot 3: Per-prompt visual gallery (representative run closest to group mean)
    by_prompt_rows = defaultdict(lambda: defaultdict(list))
    for row in per_run_rows:
        if os.path.exists(row["image_path"]):
            by_prompt_rows[row["prompt"]][(row["group"], row["type"])].append(row)

    type_order = {"SOP": 0, f"MOP-Max-{r1}": 1, "MOP-Knee": 2, f"MOP-Max-{r0}": 3}
    saved_galleries = 0
    for p, gt_map in by_prompt_rows.items():
        tiles = []
        lo, span = bounds[p]
        sorted_keys = sorted(gt_map.keys(), key=lambda x: (x[0], type_order.get(x[1], 99)))
        for key in sorted_keys:
            rows = gt_map[key]
            vals = np.array([[float(rw[r0]), float(rw[r1])] for rw in rows])
            nvals = normalize_pts(vals, lo, span)
            rep_idx = int(np.argmin(np.linalg.norm(nvals - nvals.mean(axis=0, keepdims=True), axis=1)))
            tiles.append(rows[rep_idx])

        if not tiles:
            continue

        ncols = len(tiles)
        fig, axes = plt.subplots(1, ncols, figsize=(3.4 * ncols, 4.1))
        if ncols == 1:
            axes = [axes]
        for ax, row in zip(axes, tiles):
            with Image.open(row["image_path"]) as im:
                ax.imshow(np.asarray(im))
            short_grp = row["group"].replace(" [opt:", "\n[opt:")
            ax.set_title(
                f"{short_grp}\n{row['type']} (s{row['seed']}, k{int(row['k_idx']):02d})\n"
                f"{r0.upper()}={float(row[r0]):.2f} | {r1.upper()}={float(row[r1]):.2f}",
                fontsize=8,
            )
            ax.axis("off")

        fig.suptitle(p[:90], fontsize=10, y=1.02)
        gal_png = os.path.join(out_dir, f"gallery_{safe_name(p)}.png")
        fig.savefig(gal_png, dpi=140, bbox_inches="tight")
        plt.close(fig)
        saved_galleries += 1

    print(f"\nSaved {len(prompts)} per-prompt plots + summary plot: {sum_png}")
    print(f"Saved {saved_galleries} visual galleries into {out_dir}")
    print(f"Saved CSVs: {sum_csv}, {run_csv}")


def parse_args():
    parser = argparse.ArgumentParser(description="Analyze SOP, MOP, and SOP-vs-MOP experiments")
    parser.add_argument("--mode", type=str, required=True, choices=["sop", "mop", "compare"])
    parser.add_argument("--dirs", type=str, nargs="+", required=True, help="One or more experiment directories")
    parser.add_argument("--out_dir", type=str, default=None, help="Where to save plots & CSVs (defaults to first --dirs)")
    parser.add_argument("--methods", type=str, nargs="+", default=None, help="Filter by run_tag or full label")
    parser.add_argument("--baseline", type=str, default=None, help="Baseline method for Wilcoxon test in summary table")
    parser.add_argument("--metric", type=str, default="clip", help="Target metric for --mode sop")
    parser.add_argument("--rewards", type=str, nargs="+", default=["clip", "aesthetic"], help="Rewards for mop/compare")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(args.dirs[0], "analysis")
    os.makedirs(out_dir, exist_ok=True)

    records = load_records(args.dirs)
    print(f"[Load] Loaded {len(records)} run records from {args.dirs}")

    if args.mode == "sop":
        analyze_sop(
            records,
            metric=args.metric.lower(),
            methods=args.methods,
            out_dir=out_dir,
            baseline=args.baseline,
        )
    elif args.mode == "mop":
        analyze_mop(
            records,
            rewards=[r.lower() for r in args.rewards],
            methods=args.methods,
            out_dir=out_dir,
            baseline=args.baseline,
        )
    elif args.mode == "compare":
        analyze_compare(
            records,
            rewards=[r.lower() for r in args.rewards],
            methods=args.methods,
            out_dir=out_dir,
        )


if __name__ == "__main__":
    main()