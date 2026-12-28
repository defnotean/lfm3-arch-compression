"""Exact Apples-to-Apples Evaluation Harness for Real Upstream FITQ 2.0 Checkpoints (Colab Linux GPU).

Loads a converted/healed FITQ 2.0 checkpoint directly into transformers Lfm2MoeForCausalLM using
FITQ's OWN official fitq.eval_weights._apply_hx_layer() + block-128 A8 activation hooks (zero
approximations!). Evaluates exact 128,000-logit FP32 WikiText-2 raw test (143x2048), live 2K NIAH
+ Unseen Incident Log 2K (<think></think> patch), and paired lm-eval (7 tasks, seed=42, 0-shot GSM8K).
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

from fitq.convert.families.registry import load_arch
from fitq.eval_weights import _apply_hx_layer
from fitq.format.container import HxFile

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
BASELINE_BF16_GB = 15.773
BF16_WT2_PPL = 33.9324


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


def _format_chat_standard(tok, q: str) -> str:
    try:
        return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"User: {q}\nAssistant:"


def _format_chat_nothink(tok, q: str) -> str:
    rendered = _format_chat_standard(tok, q)
    if rendered.endswith("<|im_start|>assistant\n"):
        rendered = rendered + "<think></think>\n"
    return rendered


def _patch_chat_template_nothink() -> None:
    if getattr(PreTrainedTokenizerBase.apply_chat_template, "_showdown_patched", False):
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

    _patched_act._showdown_patched = True  # type: ignore[attr-defined]
    PreTrainedTokenizerBase.apply_chat_template = _patched_act


def _save_outcomes(path: str, oc: Dict[str, Dict[Any, int]]) -> None:
    ser = {k: {json.dumps(ik): iv for ik, iv in v.items()} for k, v in oc.items()}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(ser, f)


def _dir_safetensors_bytes(model_dir: str) -> int:
    return sum(
        os.path.getsize(os.path.join(model_dir, fn))
        for fn in os.listdir(model_dir)
        if fn.endswith(".safetensors")
    )


def _build_lin_names(hx: HxFile, n_layers: int) -> Dict[Tuple[int, str], str]:
    lin_names: Dict[Tuple[int, str], str] = {}
    rx = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
    for tname, ent in hx.tensors.items():
        if ent.get("kind") == "exact":
            continue
        if ent.get("role") in ("experts", "embedding", "head"):
            continue
        m = rx.search(tname)
        if not m:
            continue
        li = int(m.group(1))
        short_name = m.group(2)
        if 0 <= li < n_layers:
            lin_names[(li, short_name)] = tname
    return lin_names


def load_fitq_as_hf(base_model_id: str, fitq_dir: str, activation: str = "a8") -> Tuple[nn.Module, Any, Dict[str, Any]]:
    """Materialize a FITQ 2.0 checkpoint inside HF Lfm2MoeForCausalLM with official A8 hooks."""
    hx = HxFile(fitq_dir)
    # Use FITQ's arch helper for exact layer naming/experts mapping
    from fitq.convert.settings import for_model
    st = for_model(base_model_id)

    class _MinArch:
        pass

    arch = _MinArch()
    arch.st = st
    arch.dev = torch.device("cuda")
    arch.layer_prefix = lambda li: st.layer_prefix(li)
    arch.experts = lambda lay: (
        lay.feed_forward.experts
        if hasattr(lay, "feed_forward") and hasattr(lay.feed_forward, "experts")
        else None
    )

    print(f"[FITQ-Load] Loading base HF skeleton {base_model_id} (bfloat16) onto CUDA...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(base_model_id, torch_dtype=torch.bfloat16, device_map="cuda")
    model.eval().requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(fitq_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    n_layers = len(model.model.layers)
    lin_names = _build_lin_names(hx, n_layers)

    tot_applied = 0
    tot_a8 = 0
    for li in range(n_layers):
        lay = model.model.layers[li]
        n_ap, n_a8 = _apply_hx_layer(
            arch, lay, li, hx, lin_names, activation=activation, sim_tp=1
        )
        tot_applied += n_ap
        tot_a8 += n_a8

    # Apply final norm, embedding, and head from FITQ checkpoint
    emb_name = st.prefix + st.arch["embedding"]
    norm_name = st.prefix + st.arch["final_norm"]
    if norm_name in hx.tensors:
        model.model.embedding_norm.weight.data.copy_(hx.weight(norm_name).to("cuda", dtype=torch.bfloat16))
    if emb_name in hx.tensors:
        emb_w = hx.weight(emb_name).to("cuda", dtype=torch.bfloat16)
        model.model.embed_tokens.weight.data.copy_(emb_w)

    # Quantized head override (if present separately in FITQ manifest)
    head_name = st.arch.get("head", "lm_head.weight")
    if head_name in hx.tensors and not getattr(model.config, "tie_word_embeddings", False):
        model.lm_head.weight.data.copy_(hx.weight(head_name).to("cuda", dtype=torch.bfloat16))
    elif head_name in hx.tensors and hx.tensors[head_name].get("kind") != "exact":
        # Tied-embedding checkpoint stored with a quantized lm_head projection
        hw = hx.weight(head_name).to("cuda", dtype=torch.bfloat16)
        if hw.shape == model.lm_head.weight.shape:
            new_head = nn.Linear(hw.shape[1], hw.shape[0], bias=False, device="cuda", dtype=torch.bfloat16)
            new_head.weight.data.copy_(hw)
            model.lm_head = new_head
            model.tie_weights = lambda *a, **k: None  # type: ignore[method-assign]

    stats_p = os.path.join(fitq_dir, "fitq_stats.json")
    stats = json.load(open(stats_p, encoding="utf-8")) if os.path.exists(stats_p) else {}
    info = {
        "activation": activation,
        "layers_applied": n_layers,
        "tensors_applied": tot_applied,
        "a8_matrices_bound": tot_a8,
        "fitq_stats_summary": {k: v for k, v in stats.items() if k in ("avg_bpw", "bpw", "total_bytes", "weights_sha256")},
    }
    print(f"[FITQ-Load] Applied {tot_applied} tensors ({tot_a8} A8-bound) across {n_layers} layers.", flush=True)
    return model, tok, info


@torch.no_grad()
def _eval_wt2_exact(model_cand: nn.Module, m_ref: nn.Module, chunks: torch.Tensor, tag: str) -> Dict[str, Any]:
    kls_all: List[np.ndarray] = []
    nll_sum = 0.0
    cnt = t1 = hc = hc_hit = 0
    n_c = chunks.shape[0]
    t0 = time.time()
    for i in range(n_c):
        x = chunks[i : i + 1].to("cuda")
        tgt = x[:, 1:]
        rl = m_ref(input_ids=x, use_cache=False).logits[:, :-1, :].detach()
        cl = model_cand(input_ids=x, use_cache=False).logits[:, :-1, :]
        T_m1 = tgt.shape[1]
        for s in range(0, T_m1, 256):
            e = min(s + 256, T_m1)
            lp_r = F.log_softmax(rl[0, s:e, :].float(), dim=-1)
            lp_c = F.log_softmax(cl[0, s:e, :].float(), dim=-1)
            p_r = lp_r.exp()
            kl = (p_r * (lp_r - lp_c)).sum(-1).clamp(min=0.0)
            nll = -lp_c.gather(-1, tgt[0, s:e].unsqueeze(-1)).squeeze(-1)
            rm, rt1 = lp_r.max(-1)
            ct1 = lp_c.argmax(-1)
            ag = rt1 == ct1
            hm = rm.exp() >= 0.80
            kls_all.append(kl.cpu().numpy().astype(np.float32))
            nll_sum += float(nll.double().sum().item())
            cnt += int(e - s)
            t1 += int(ag.sum().item())
            hc += int(hm.sum().item())
            hc_hit += int((ag & hm).sum().item())
        del rl, cl, tgt
        if (i + 1) % 35 == 0 or (i + 1) == n_c:
            print(f"  [WT2-KLD:{tag}] {i+1}/{n_c} KL={np.concatenate(kls_all).mean():.4f} ({time.time()-t0:.1f}s)", flush=True)
    kls = np.concatenate(kls_all, axis=0)
    mn = nll_sum / max(cnt, 1)
    ppl = math.exp(mn)
    out = {
        "base": {
            "label": tag,
            "kl_method": "exact_full_vocab_fp32",
            "tokens_scored": int(cnt),
            "mean_nll": round(mn, 6),
            "ppl": round(ppl, 4),
            "ppl_ratio_vs_bf16": round(ppl / max(BF16_WT2_PPL, 1e-9), 4),
            "ppl_retention_pct": round(100.0 * BF16_WT2_PPL / max(ppl, 1e-9), 2),
            "mean_kl": round(float(kls.mean()), 5),
            "median_kl": round(float(np.median(kls)), 5),
            "p95_kl": round(float(np.percentile(kls, 95)), 5),
            "p99_kl": round(float(np.percentile(kls, 99)), 5),
            "top1_agree": round(t1 / max(cnt, 1), 5),
            "hiconf_top1_agree": round(hc_hit / max(hc, 1), 5),
        }
    }
    print(f"  [WT2-KLD:{tag} FINAL] PPL={ppl:.4f} ({out['base']['ppl_retention_pct']:.2f}%) KL={out['base']['mean_kl']:.5f} hcTop1={100*out['base']['hiconf_top1_agree']:.2f}%", flush=True)
    return out


def _eval_unseen_incident_log(model, tok, target_tokens: int = 2048, n_trials: int = 6) -> Dict[str, Any]:
    rng = random.Random(2026)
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
        ins_pos = min(max(int(len(lines) * (0.2 + 0.12 * t)), 4), len(lines) - 4)
        lines.insert(ins_pos, f"[ERROR] Critical outage detected on service `{svc}`. Escalated under ticket ID {ticket} to on-call SRE.")
        for di, ds in enumerate(distractors):
            dp = (ins_pos + 11 * (di + 1)) % (len(lines) - 2)
            dtk = f"INC-{rng.randint(1000, 9999)}-{rng.choice('ABCDEFGHJKLMNPQRSTVWXYZ')}{rng.randint(10, 99)}"
            lines.insert(dp, f"[WARN] Elevated retry rate on service `{ds}`. Tracking reference ticket ID {dtk}.")
        q = f"Review the operational log below and reply ONLY with the exact ticket ID escalated for the Critical outage on service `{svc}`.\n\n" + "\n".join(lines)
        inp = tok(_format_chat_nothink(tok, q), add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
        ans = _strip_think(tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip())
        if ticket in ans:
            hits += 1
    return {"hits": hits, "trials": n_trials, "acc": round(hits / max(n_trials, 1), 4)}


def _run_live_suite(model, tok, tag: str, niah_script: str) -> Dict[str, Any]:
    _patch_chat_template_nothink()
    prompts = {
        "math": "Solve for x: 3x + 7 = 28. Give the final integer.",
        "code": "Write a concise Python function `is_palindrome(s)` ignoring spaces and case.",
        "qa": "In two sentences, explain why ice floats on liquid water.",
    }
    gens = {}
    for k, q in prompts.items():
        inp = tok(_format_chat_standard(tok, q), add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
        raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        gens[k] = {"answer": _strip_think(raw), "had_think": "<think>" in raw}
        print(f"  [{tag}:gen:{k}] {repr(gens[k]['answer'][:140])}", flush=True)

    spec = importlib.util.spec_from_file_location("b04", niah_script)
    b04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b04)
    ni = b04.run_niah_suite(model, tok, lengths=[2048], depths=[0.2, 0.5, 0.8], trials=2)
    inc = _eval_unseen_incident_log(model, tok, target_tokens=2048, n_trials=6)
    print(f"  [{tag}:niah] single_2048={100*ni['single']['2048']['acc']:.1f}% multikey_4_2048={100*ni['multikey_4']['2048']['acc']:.1f}% | unseen-log={inc['hits']}/{inc['trials']}", flush=True)
    return {
        "generations": gens,
        "niah_2k": {"single_2048": ni["single"]["2048"]["acc"], "multikey_4_2048": ni["multikey_4"]["2048"]["acc"]},
        "unseen_incident_log_2k": inc,
    }


def _run_lmeval(model, tok, tag: str, mc_bs: int = 16, gsm_bs: int = 15) -> Tuple[Dict[str, Any], Dict[str, Dict[Any, int]]]:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    _patch_chat_template_nothink()
    t0 = time.time()
    lm_mc = HFLM(pretrained=model, tokenizer=tok, batch_size=mc_bs, max_length=2048)
    out_mc = lm_eval.simple_evaluate(model=lm_mc, tasks=["arc_easy", "arc_challenge", "piqa", "winogrande"], limit=400, batch_size=mc_bs, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
    out_hs = lm_eval.simple_evaluate(model=lm_mc, tasks=["hellaswag"], limit=300, batch_size=mc_bs, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
    out_mm = lm_eval.simple_evaluate(model=lm_mc, tasks=["mmlu"], limit=5, batch_size=mc_bs, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
    lm_gs = HFLM(pretrained=model, tokenizer=tok, batch_size=gsm_bs, max_length=2048)
    out_gs = lm_eval.simple_evaluate(model=lm_gs, tasks=["gsm8k"], limit=60, num_fewshot=0, apply_chat_template=True, batch_size=gsm_bs, gen_kwargs={"max_gen_toks": 256}, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)

    merged_r, merged_s = {}, {}
    for b in (out_mc, out_hs, out_mm, out_gs):
        merged_r.update(b.get("results", {}))
        merged_s.update(b.get("samples", {}))

    summary: Dict[str, Any] = {"elapsed_sec": round(time.time() - t0, 1)}
    outcomes: Dict[str, Dict[Any, int]] = {}
    for key, tn, sm, rm in [
        ("arc_easy", "arc_easy", "acc", "acc,none"),
        ("arc_challenge_norm", "arc_challenge", "acc_norm", "acc_norm,none"),
        ("piqa_norm", "piqa", "acc_norm", "acc_norm,none"),
        ("winogrande", "winogrande", "acc", "acc,none"),
        ("hellaswag_norm", "hellaswag", "acc_norm", "acc_norm,none"),
    ]:
        if tn in merged_r:
            v = merged_r[tn].get(rm, merged_r[tn].get(sm))
            if v is not None:
                summary[key] = round(float(v), 5)
        if tn in merged_s:
            outcomes[key] = {int(r["doc_id"]): int(round(float(r[sm]))) for r in merged_s[tn] if r.get("filter", "none") == "none" and sm in r}

    mm_b = {}
    for tn, rows in merged_s.items():
        if tn.startswith("mmlu_"):
            for r in rows:
                if r.get("filter", "none") == "none" and "acc" in r:
                    mm_b[(tn, int(r["doc_id"]))] = int(round(float(r["acc"])))
    if mm_b:
        outcomes["mmlu"] = mm_b
        summary["mmlu"] = round(float(np.mean(list(mm_b.values()))), 5)

    if "gsm8k" in merged_s:
        gs, gf = {}, {}
        for r in merged_s["gsm8k"]:
            if r.get("exact_match") is None:
                continue
            if r.get("filter") == "strict-match":
                gs[int(r["doc_id"])] = int(round(float(r["exact_match"])))
            elif r.get("filter") == "flexible-extract":
                gf[int(r["doc_id"])] = int(round(float(r["exact_match"])))
        if gs:
            outcomes["gsm8k_strict"] = gs
            summary["gsm8k_strict"] = round(float(np.mean(list(gs.values()))), 5)
        if gf:
            outcomes["gsm8k_flexible"] = gf
            summary["gsm8k_flexible"] = round(float(np.mean(list(gf.values()))), 5)

    print(f"  [lm-eval:{tag}] SUMMARY: {summary}", flush=True)
    return summary, outcomes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="LiquidAI/LFM2.5-8B-A1B")
    ap.add_argument("--fitq-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--chunks-pt", required=True)
    ap.add_argument("--niah-script", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--outcomes-json", required=True)
    ap.add_argument("--activation", default="a8", choices=["a8", "a16"])
    args = ap.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    t_all = time.time()

    sz = _dir_safetensors_bytes(args.fitq_dir)
    exp_info = {
        "save_dir": args.fitq_dir,
        "safetensors_bytes": sz,
        "safetensors_gb": round(sz / 1e9, 4),
        "safetensors_gib": round(sz / (1024**3), 4),
        "safetensors_mb": round(sz / (1024**2), 2),
    }
    print(f"=== Upstream FITQ 2.0 Eval: {args.tag} | {exp_info['safetensors_gib']:.4f} GiB ({sz:,} B) | act={args.activation} ===", flush=True)

    # Load BF16 reference first on CPU/CUDA (Colab A100/L4 has plenty of RAM; L4 24GB VRAM fits m_ref + decoded cand? Load m_ref with device_map='auto' if VRAM tight!)
    free_gb = torch.cuda.mem_get_info()[0] / (1024**3)
    ref_dev = "cuda" if free_gb >= 36.0 else "cpu"
    print(f"[FITQ-Eval] GPU free={free_gb:.1f} GiB -> m_ref initial device={ref_dev}", flush=True)

    cand, tok, load_info = load_fitq_as_hf(args.base_model, args.fitq_dir, activation=args.activation)
    chunks = torch.load(args.chunks_pt, weights_only=True)

    if ref_dev == "cpu":
        m_ref = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cpu")
        m_ref.eval().requires_grad_(False)
        # Keep cand on GPU, run m_ref on CPU? Too slow! Instead swap cand/m_ref or use accelerate auto
        del m_ref
        _free()
        m_ref = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map={"model.embed_tokens": "cuda", "model.embedding_norm": "cuda", "lm_head": "cuda", **{f"model.layers.{i}": ("cuda" if i < 6 else "cpu") for i in range(24)}})
        m_ref.eval().requires_grad_(False)
    else:
        m_ref = AutoModelForCausalLM.from_pretrained(args.base_model, torch_dtype=torch.bfloat16, device_map="cuda")
        m_ref.eval().requires_grad_(False)

    wt2 = _eval_wt2_exact(cand, m_ref, chunks, args.tag)
    del m_ref
    _free()

    live = _run_live_suite(cand, tok, args.tag, args.niah_script)
    lm, oc = _run_lmeval(cand, tok, args.tag)
    _save_outcomes(args.outcomes_json, oc)

    entry = {
        "source": "upstream_fitq_v2.0.3",
        "export": exp_info,
        "load_info": load_info,
        "wt2_test": wt2,
        "live_suite": live,
        "lmeval": lm,
        "elapsed_sec": round(time.time() - t_all, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    out_all = json.load(open(args.out_json, encoding="utf-8")) if os.path.exists(args.out_json) else {}
    out_all[args.tag] = entry
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out_all, f, indent=2)
    print(f"\n[DONE] Saved {args.tag} -> {args.out_json} in {entry['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
