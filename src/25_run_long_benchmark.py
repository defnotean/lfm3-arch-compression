"""Publication-Grade 9,613-Item Paired Long Benchmark: Original BF16 vs EXL3-1.90G-Ultra (+0 B).

Runs identically seeded tasks (seed=42, <think></think>\\n chat-template patch) in either mode:
  --mode exl3   (runs in D:\\lfm3-upstream\\venv-exl3, exllamav3 v1.7.6, Cache=6144)
  --mode bf16   (runs in main .venv, load_lfm25_hybrid + HFLM, OOM-safe batching)

Tasks (9,613 paired lm-eval items + 48 long-context 2K/4K retrieval trials):
  - arc_easy:       FULL test set (n=2,376)
  - arc_challenge:  FULL test set (n=1,172, acc_norm)
  - piqa:           FULL test set (n=1,838, acc_norm)
  - winogrande:     FULL test set (n=1,267)
  - hellaswag:      n=1,000 (acc_norm)
  - mmlu:           n=1,710 (limit=30 per subject x 57 subjects)
  - gsm8k:          n=250 (0-shot, apply_chat_template=True, max_gen_toks=256)
  - long_context:   NIAH Single (2K/4K, 6 each) + NIAH 4-Key (2K/4K, 6 each) + Unseen Incident Log (2K/4K, 12 each)

Per-task incremental checkpointing allows clean --resume without re-running completed tasks.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common import save_json, set_seed
from moe_utils import MOE_MODEL_ID, load_lfm25_hybrid

# Load shared helpers from 20_eval_upstream_exl3.py only when needed in exl3 mode
import random
import re
from transformers.tokenization_utils_base import PreTrainedTokenizerBase


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _strip_think(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if cleaned.startswith("<think>"):
        cleaned = cleaned[len("<think>") :].strip()
    return cleaned


def _format_chat_nothink(tok, q: str) -> str:
    try:
        rendered = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    except Exception:
        rendered = f"User: {q}\nAssistant:"
    if rendered.endswith("<|im_start|>assistant\n"):
        rendered = rendered + "<think></think>\n"
    return rendered


def _patch_chat_template_nothink() -> None:
    if getattr(PreTrainedTokenizerBase.apply_chat_template, "_longbench_patched", False):
        return
    orig_act = PreTrainedTokenizerBase.apply_chat_template

    def _patched_act(self, *args, **kwargs):
        kwargs.setdefault("enable_thinking", False)
        add_gen = bool(kwargs.get("add_generation_prompt", False))
        tokenize = bool(kwargs.get("tokenize", True))
        try:
            out = orig_act(self, *args, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            out = orig_act(self, *args, **kwargs)
        if not tokenize and add_gen and isinstance(out, str) and out.endswith("<|im_start|>assistant\n"):
            out = out + "<think></think>\n"
        return out

    _patched_act._longbench_patched = True  # type: ignore[attr-defined]
    PreTrainedTokenizerBase.apply_chat_template = _patched_act


def _save_outcomes(path: str, oc: Dict[str, Dict[Any, int]]) -> None:
    ser = {k: {json.dumps(ik): iv for ik, iv in v.items()} for k, v in oc.items()}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ser, f)


def _load_outcomes(path: str) -> Dict[str, Dict[Any, int]]:
    if not os.path.exists(path):
        return {}
    raw = json.load(open(path, encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        out[k] = {
            (tuple(json.loads(ik)) if isinstance(json.loads(ik), list) else json.loads(ik)): iv
            for ik, iv in v.items()
        }
    return out


def _eval_unseen_incident_log(adapter, tok, target_tokens: int, n_trials: int, seed: int) -> Dict[str, Any]:
    rng = random.Random(seed)
    services = ["billing-api", "auth-gw", "search-idx", "media-cdn", "queue-wrk", "ledger-db"]
    pad_events = [
        "[INFO] Health check passed for worker pool in us-east-1.",
        "[DEBUG] Cache hit ratio stabilized at 94.2% over the past minute.",
        "[INFO] Periodic TLS certificate check succeeded; expires in 64 days.",
        "[INFO] Snapshot backup job completed with zero warnings.",
        "[DEBUG] Read replica lag measured at 11 ms across standby nodes.",
    ]
    hits = 0
    for t in range(n_trials):
        svc = services[t % len(services)]
        ticket = f"INC-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}{rng.randint(10, 99)}"
        n_lines = max(20, int(target_tokens / 13.5))
        lines = [rng.choice(pad_events) for _ in range(n_lines)]
        distractors = [s for s in services if s != svc][:3]
        ins_pos = min(max(int(len(lines) * (0.15 + 0.7 * ((t + 0.5) / n_trials))), 4), len(lines) - 4)
        lines.insert(ins_pos, f"[ERROR] Critical outage detected on service `{svc}`. Escalated under ticket ID {ticket} to on-call SRE.")
        for di, ds in enumerate(distractors):
            dp = (ins_pos + 13 * (di + 1)) % (len(lines) - 2)
            dtk = f"INC-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}{rng.randint(10, 99)}"
            lines.insert(dp, f"[WARN] Elevated retry rate on service `{ds}`. Tracking reference ticket ID {dtk}.")
        q = f"Review the operational log below and reply ONLY with the exact ticket ID escalated for the Critical outage on service `{svc}`.\n\n" + "\n".join(lines)
        inp = tok(_format_chat_nothink(tok, q), add_special_tokens=False, return_tensors="pt")["input_ids"]
        if hasattr(adapter, "model") and hasattr(adapter, "cache"):
            out = adapter.generate(inp, max_new_tokens=64, do_sample=False)
        else:
            with torch.no_grad():
                out = adapter.generate(
                    inp.to("cuda"),
                    attention_mask=torch.ones_like(inp, device="cuda"),
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
        ans = _strip_think(tok.decode(out[0][inp.shape[1] :], skip_special_tokens=True).strip())
        if ticket in ans:
            hits += 1
    return {"hits": int(hits), "trials": int(n_trials), "acc": round(hits / max(n_trials, 1), 4)}


def _extract_task(merged_r: dict, merged_s: dict, out_key: str, task_name: str, sm: str, rm: str):
    score = None
    if task_name in merged_r:
        v = merged_r[task_name].get(rm, merged_r[task_name].get(sm))
        if v is not None:
            score = round(float(v), 5)
    oc = {}
    if task_name in merged_s:
        oc = {int(r["doc_id"]): int(round(float(r[sm]))) for r in merged_s[task_name] if r.get("filter", "none") == "none" and sm in r}
    return score, oc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["exl3", "bf16"], required=True)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-json", default=os.path.join(PROJ_DIR, "results", "phase5_moe", "25_long_bench_raw.json"))
    ap.add_argument("--outcomes-json", default=None)
    ap.add_argument("--gpu-layers", type=int, default=14)
    ap.add_argument("--mc-bs", type=int, default=16)
    ap.add_argument("--gsm-bs", type=int, default=16)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    set_seed(42)
    _patch_chat_template_nothink()
    if args.outcomes_json is None:
        args.outcomes_json = os.path.join(PROJ_DIR, "cache", f"long_bench_outcomes_{args.tag}.json")

    raw_all = json.load(open(args.out_json, encoding="utf-8")) if os.path.exists(args.out_json) else {}
    entry = raw_all.get(args.tag, {}) if args.resume else {}
    entry.setdefault("tag", args.tag)
    entry.setdefault("mode", args.mode)
    entry.setdefault("scores", {})
    entry.setdefault("timings_sec", {})
    outcomes = _load_outcomes(args.outcomes_json) if args.resume else {}

    def _flush() -> None:
        raw_all[args.tag] = entry
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        save_json(raw_all, args.out_json)
        _save_outcomes(args.outcomes_json, outcomes)

    import lm_eval

    t_all = time.time()
    print(f"=== Long Benchmark [{args.mode}] tag={args.tag} resume={args.resume} ===", flush=True)

    if args.mode == "exl3":
        assert args.model_dir, "--model-dir required for exl3 mode"
        spec20 = importlib.util.spec_from_file_location("e20", os.path.join(SRC_DIR, "20_eval_upstream_exl3.py"))
        e20 = importlib.util.module_from_spec(spec20)
        spec20.loader.exec_module(e20)
        from exllamav3 import Cache, Config, Model

        cfg = Config.from_directory(args.model_dir)
        model = Model.from_config(cfg)
        cache = Cache(model, max_num_tokens=6144)
        model.load(device="cuda:0", progressbar=False)
        bpw_l, bpw_h, _ = model.get_storage_info()
        entry["model_dir"] = args.model_dir
        entry["safetensors_bytes"] = os.path.getsize(os.path.join(args.model_dir, "model.safetensors"))
        entry["bpw_layer"] = round(float(bpw_l), 4)
        entry["bpw_head"] = round(float(bpw_h), 4)
        entry["fresh_vram_mb"] = round(torch.cuda.memory_allocated() / (1024**2), 1)
        tok = AutoTokenizer.from_pretrained(args.model_dir)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        ExLlamaV3LM = e20._build_exl3_lmeval_class()
        lm_mc = ExLlamaV3LM(model, tok, cache=cache, max_length=2048)
        lm_gsm = lm_mc
        gen_adapter = e20.ExLlamaV3GenAdapter(model, tok, cache=cache)
        mc_bs = 1
        gsm_bs = 1
    else:
        from lm_eval.models.huggingface import HFLM
        m_bf, tok = load_lfm25_hybrid(MOE_MODEL_ID, gpu_layers=args.gpu_layers, dtype=torch.bfloat16)
        m_bf.eval()
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        entry["model_id"] = MOE_MODEL_ID
        entry["gpu_layers"] = args.gpu_layers
        entry["fresh_vram_mb"] = round(torch.cuda.memory_allocated() / (1024**2), 1)
        lm_mc = HFLM(pretrained=m_bf, tokenizer=tok, backend="causal", batch_size=args.mc_bs, max_length=2048)
        lm_gsm = HFLM(pretrained=m_bf, tokenizer=tok, backend="causal", batch_size=args.gsm_bs, max_length=2048)
        gen_adapter = m_bf
        mc_bs = args.mc_bs
        gsm_bs = args.gsm_bs

    task_specs = [
        ("arc_easy", "arc_easy", None, "acc", "acc,none"),
        ("arc_challenge_norm", "arc_challenge", None, "acc_norm", "acc_norm,none"),
        ("piqa_norm", "piqa", None, "acc_norm", "acc_norm,none"),
        ("winogrande", "winogrande", None, "acc", "acc,none"),
        ("hellaswag_norm", "hellaswag", 1000, "acc_norm", "acc_norm,none"),
    ]

    for out_key, tn, lim, sm, rm in task_specs:
        if args.resume and out_key in entry["scores"] and out_key in outcomes:
            print(f"  [SKIP] {out_key} already completed ({entry['scores'][out_key]})", flush=True)
            continue
        t0 = time.time()
        print(f"\n[Task] {out_key} (task={tn}, limit={lim}, bs={mc_bs})...", flush=True)
        res = lm_eval.simple_evaluate(
            model=lm_mc, tasks=[tn], limit=lim, batch_size=mc_bs,
            random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True,
        )
        sc, oc = _extract_task(res.get("results", {}), res.get("samples", {}), out_key, tn, sm, rm)
        entry["scores"][out_key] = sc
        entry["timings_sec"][out_key] = round(time.time() - t0, 1)
        outcomes[out_key] = oc
        _flush()
        print(f"  [DONE] {out_key}: acc={sc:.5f} n={len(oc)} ({entry['timings_sec'][out_key]}s)", flush=True)

    # MMLU (30 items per subject x 57 subjects = 1,710 items)
    if not (args.resume and "mmlu" in entry["scores"] and "mmlu" in outcomes):
        t0 = time.time()
        print(f"\n[Task] mmlu (limit=30/subj, bs={mc_bs})...", flush=True)
        res_mm = lm_eval.simple_evaluate(
            model=lm_mc, tasks=["mmlu"], limit=30, batch_size=mc_bs,
            random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True,
        )
        mm_b = {}
        for tn, rows in res_mm.get("samples", {}).items():
            if tn.startswith("mmlu_"):
                for r in rows:
                    if r.get("filter", "none") == "none" and "acc" in r:
                        mm_b[(tn, int(r["doc_id"]))] = int(round(float(r["acc"])))
        outcomes["mmlu"] = mm_b
        entry["scores"]["mmlu"] = round(float(np.mean(list(mm_b.values()))), 5)
        entry["timings_sec"]["mmlu"] = round(time.time() - t0, 1)
        _flush()
        print(f"  [DONE] mmlu: acc={entry['scores']['mmlu']:.5f} n={len(mm_b)} ({entry['timings_sec']['mmlu']}s)", flush=True)

    # GSM8K (250 items, 0-shot, chat template)
    if not (args.resume and "gsm8k_flexible" in entry["scores"] and "gsm8k_flexible" in outcomes):
        t0 = time.time()
        print(f"\n[Task] gsm8k (limit=250, 0-shot, bs={gsm_bs})...", flush=True)
        res_gs = lm_eval.simple_evaluate(
            model=lm_gsm, tasks=["gsm8k"], limit=250, num_fewshot=0,
            apply_chat_template=True, batch_size=gsm_bs,
            gen_kwargs={"max_gen_toks": 256},
            random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True,
        )
        gs, gf = {}, {}
        for r in res_gs.get("samples", {}).get("gsm8k", []):
            if r.get("exact_match") is None:
                continue
            if r.get("filter") == "strict-match":
                gs[int(r["doc_id"])] = int(round(float(r["exact_match"])))
            elif r.get("filter") == "flexible-extract":
                gf[int(r["doc_id"])] = int(round(float(r["exact_match"])))
        outcomes["gsm8k_strict"] = gs
        outcomes["gsm8k_flexible"] = gf
        entry["scores"]["gsm8k_strict"] = round(float(np.mean(list(gs.values()))), 5) if gs else 0.0
        entry["scores"]["gsm8k_flexible"] = round(float(np.mean(list(gf.values()))), 5) if gf else 0.0
        entry["timings_sec"]["gsm8k"] = round(time.time() - t0, 1)
        _flush()
        print(f"  [DONE] gsm8k: strict={entry['scores']['gsm8k_strict']:.5f} flex={entry['scores']['gsm8k_flexible']:.5f} n={len(gf)} ({entry['timings_sec']['gsm8k']}s)", flush=True)

    # Long-Context Retrieval (2K & 4K)
    if not (args.resume and "long_context" in entry):
        t0 = time.time()
        print("\n[Task] long_context (NIAH 2K/4K + Unseen Incident Log 2K/4K)...", flush=True)
        spec04 = importlib.util.spec_from_file_location("b04", os.path.join(SRC_DIR, "04_baseline_capabilities.py"))
        b04 = importlib.util.module_from_spec(spec04)
        spec04.loader.exec_module(b04)
        ni = b04.run_niah_suite(gen_adapter, tok, lengths=[2048, 4096], depths=[0.2, 0.5, 0.8], trials=2)
        inc_2k = _eval_unseen_incident_log(gen_adapter, tok, target_tokens=2048, n_trials=12, seed=2026)
        inc_4k = _eval_unseen_incident_log(gen_adapter, tok, target_tokens=4096, n_trials=12, seed=2027)
        entry["long_context"] = {
            "niah_single_2k": ni["single"]["2048"]["acc"],
            "niah_single_4k": ni["single"]["4096"]["acc"],
            "niah_4key_2k": ni["multikey_4"]["2048"]["acc"],
            "niah_4key_4k": ni["multikey_4"]["4096"]["acc"],
            "unseen_log_2k": inc_2k,
            "unseen_log_4k": inc_4k,
        }
        entry["timings_sec"]["long_context"] = round(time.time() - t0, 1)
        _flush()
        print(f"  [DONE] long_context: {entry['long_context']} ({entry['timings_sec']['long_context']}s)", flush=True)

    entry["total_elapsed_sec"] = round(time.time() - t_all, 1)
    _flush()
    print(f"\n=== COMPLETE [{args.tag}] in {entry['total_elapsed_sec']}s -> {args.out_json} ===", flush=True)


if __name__ == "__main__":
    main()
