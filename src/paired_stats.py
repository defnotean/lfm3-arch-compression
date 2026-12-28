"""Exact paired McNemar's test and paired bootstrap CIs across lm-eval sample JSONLs."""
import argparse
import glob
import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)


def exact_mcnemar(
    base_ok: Sequence[int],
    comp_ok: Sequence[int],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    b_arr = np.asarray(base_ok, dtype=np.int64)
    c_arr = np.asarray(comp_ok, dtype=np.int64)
    assert len(b_arr) == len(c_arr) and len(b_arr) > 0, "Mismatched or empty paired arrays"

    both_ok = int(((b_arr == 1) & (c_arr == 1)).sum())
    both_fail = int(((b_arr == 0) & (c_arr == 0)).sum())
    b_reg = int(((b_arr == 1) & (c_arr == 0)).sum())  # base=1, comp=0 (regressions)
    c_imp = int(((b_arr == 0) & (c_arr == 1)).sum())  # base=0, comp=1 (improvements)

    n_disc = b_reg + c_imp
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(binomtest(min(b_reg, c_imp), n_disc, 0.5).pvalue)

    diffs = (c_arr - b_arr).astype(np.float64)
    delta = float(diffs.mean())
    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_lo = float(np.percentile(boot_means, 2.5))
    ci_hi = float(np.percentile(boot_means, 97.5))

    return {
        "n": int(n),
        "base_acc": round(float(b_arr.mean()), 5),
        "comp_acc": round(float(c_arr.mean()), 5),
        "delta": round(delta, 5),
        "ci95_lo": round(ci_lo, 5),
        "ci95_hi": round(ci_hi, 5),
        "both_ok": both_ok,
        "both_fail": both_fail,
        "regressions_b": b_reg,
        "improvements_c": c_imp,
        "mcnemar_p": p_val,
    }


def _iter_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _first_match(pattern: str) -> str | None:
    files = sorted(glob.glob(pattern, recursive=True))
    return files[0] if files else None


def load_task_outcomes(lm_eval_dir: str) -> Dict[str, Dict[Any, int]]:
    """Parse binary per-item outcomes from lm-eval JSONL logs.

    For gsm8k_ifeval, always picks the earliest timestamped sample file so
    chat-templated runs are matched cleanly (ignoring un-templated retries).
    """
    out: Dict[str, Dict[Any, int]] = {}

    mc_specs = [
        ("arc_easy", "mc_suite/**/samples_arc_easy_*.jsonl", "acc"),
        ("arc_challenge_norm", "mc_suite/**/samples_arc_challenge_*.jsonl", "acc_norm"),
        ("piqa_norm", "mc_suite/**/samples_piqa_*.jsonl", "acc_norm"),
        ("winogrande", "mc_suite/**/samples_winogrande_*.jsonl", "acc"),
        ("hellaswag_norm", "hellaswag/**/samples_hellaswag_*.jsonl", "acc_norm"),
    ]
    for task_key, pat, metric in mc_specs:
        fp = _first_match(os.path.join(lm_eval_dir, pat))
        if fp is None:
            continue
        bucket: Dict[Any, int] = {}
        for row in _iter_jsonl(fp):
            if row.get("filter", "none") != "none":
                continue
            bucket[int(row["doc_id"])] = int(round(float(row[metric])))
        out[task_key] = bucket

    # MMLU: union across all 57 subjects keyed by (subject, doc_id)
    mmlu_files = sorted(glob.glob(os.path.join(lm_eval_dir, "mmlu", "**", "samples_mmlu_*.jsonl"), recursive=True))
    if mmlu_files:
        # Deduplicate per subject by keeping earliest timestamped file per subject
        by_subj: Dict[str, str] = {}
        for fp in mmlu_files:
            bn = os.path.basename(fp)
            # samples_mmlu_<subject>_<timestamp>.jsonl
            subj = bn.split("_202", 1)[0]
            by_subj.setdefault(subj, fp)
        mmlu_bucket: Dict[Any, int] = {}
        for subj, fp in sorted(by_subj.items()):
            for row in _iter_jsonl(fp):
                if row.get("filter", "none") != "none":
                    continue
                mmlu_bucket[(subj, int(row["doc_id"]))] = int(round(float(row["acc"])))
        out["mmlu"] = mmlu_bucket

    # GSM8K: earliest timestamped run only
    gsm_fp = _first_match(os.path.join(lm_eval_dir, "gsm8k_ifeval", "**", "samples_gsm8k_*.jsonl"))
    if gsm_fp is not None:
        g_strict: Dict[Any, int] = {}
        g_flex: Dict[Any, int] = {}
        for row in _iter_jsonl(gsm_fp):
            filt = row.get("filter", "")
            val = int(round(float(row["exact_match"])))
            if filt == "strict-match":
                g_strict[int(row["doc_id"])] = val
            elif filt == "flexible-extract":
                g_flex[int(row["doc_id"])] = val
        if g_strict:
            out["gsm8k_strict"] = g_strict
        if g_flex:
            out["gsm8k_flex"] = g_flex

    # IFEval: earliest timestamped run only
    if_fp = _first_match(os.path.join(lm_eval_dir, "gsm8k_ifeval", "**", "samples_ifeval_*.jsonl"))
    if if_fp is not None:
        p_strict: Dict[Any, int] = {}
        i_strict: Dict[Any, int] = {}
        for row in _iter_jsonl(if_fp):
            if row.get("filter", "none") != "none":
                continue
            did = int(row["doc_id"])
            p_strict[did] = int(bool(row["prompt_level_strict_acc"]))
            for idx, v in enumerate(row["inst_level_strict_acc"]):
                i_strict[(did, idx)] = int(bool(v))
        out["ifeval_prompt_strict"] = p_strict
        out["ifeval_inst_strict"] = i_strict

    return out


def compare_dirs(base_dir: str, comp_dir: str, n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
    base_out = load_task_outcomes(base_dir)
    comp_out = load_task_outcomes(comp_dir)
    order = [
        "arc_easy",
        "arc_challenge_norm",
        "piqa_norm",
        "winogrande",
        "hellaswag_norm",
        "mmlu",
        "gsm8k_strict",
        "gsm8k_flex",
        "ifeval_prompt_strict",
        "ifeval_inst_strict",
    ]
    res: Dict[str, Any] = {}
    for task in order:
        if task not in base_out or task not in comp_out:
            continue
        common_keys = sorted(set(base_out[task].keys()) & set(comp_out[task].keys()))
        if not common_keys:
            continue
        b_seq = [base_out[task][k] for k in common_keys]
        c_seq = [comp_out[task][k] for k in common_keys]
        res[task] = exact_mcnemar(b_seq, c_seq, n_boot=n_boot, seed=seed)
    return res


def _print_table(title: str, stats: Dict[str, Any]) -> None:
    print(f"\n=== Paired McNemar: {title} ===")
    print(f"{'Task':22s} | {'n':>4s} | {'Base%':>6s} | {'Comp%':>6s} | {'Delta':>7s} | {'95% CI':>17s} | {'b(reg)':>6s} | {'c(imp)':>6s} | {'p-val':>9s}")
    print("-" * 105)
    for task, s in stats.items():
        sig = " *" if s["mcnemar_p"] < 0.05 else ""
        ci = f"[{100*s['ci95_lo']:+5.2f}, {100*s['ci95_hi']:+5.2f}]"
        print(
            f"{task:22s} | {s['n']:4d} | {100*s['base_acc']:6.2f} | {100*s['comp_acc']:6.2f} | "
            f"{100*s['delta']:+6.2f}% | {ci:>17s} | {s['regressions_b']:6d} | {s['improvements_c']:6d} | "
            f"{s['mcnemar_p']:8.4g}{sig}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute exact paired McNemar stats vs Stage A baseline.")
    parser.add_argument("--base", default=os.path.join(PROJ_DIR, "results", "phase1_fixed", "lm_eval"))
    parser.add_argument("--cons", default=os.path.join(PROJ_DIR, "results", "phase4", "lm_eval", "conservative_20"))
    parser.add_argument("--champ", default=os.path.join(PROJ_DIR, "results", "phase4", "lm_eval", "champion_30"))
    parser.add_argument("--out", default=os.path.join(PROJ_DIR, "results", "phase4", "paired_mcnemar.json"))
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    payload = {
        "base_dir": args.base,
        "comparisons": {},
    }
    for label, cdir in [("conservative_20", args.cons), ("champion_30", args.champ)]:
        if os.path.isdir(cdir):
            st = compare_dirs(args.base, cdir, n_boot=args.n_boot, seed=42)
            payload["comparisons"][label] = st
            _print_table(f"baseline vs {label}", st)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
