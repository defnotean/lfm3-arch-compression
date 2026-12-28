"""Stage F2: EXL3/FITQ Exact Full-Vocab WikiText-2 Test Scorecard, Fixed Live Gen, & Paired lm-eval.

Evaluates:
  - LiquidAI/LFM2.5-8B-A1B BF16 baseline (15.773 GiB)
  - Pure W4_g128 (5.06 GiB, zero architecture edit control)
  - Pure W2_g64 (~3.4 GiB, zero architecture edit control)
  - models/lfm25-1t-equiv-preheal (2.204 GiB, zero-shot conditioned GPTQ-2bit + AW-CALDERA + Q8 spine)
  - models/lfm25-1t-equiv-clean (1.964 GiB = 8.03x full / 11.31x experts / 3.00x beyond MXFP4)
  - models/lfm25-1t-equiv-clean + TEAL-30%
  - models/lfm25-1t-equiv-clean + AdaTopK(tau=0.85, min_k=2)

EXL3 / FITQ Standard:
  - Salesforce/wikitext, wikitext-2-raw-v1, split="test"
  - Non-overlapping 2048-token chunks (exact FP64 accumulated NLL -> PPL & PPL Retention %)
  - Exact full-vocabulary (128,000 logits, FP32) Mean KLD, P99 KLD, top1_agree, hcTop1 (no top-K tail lumping!)
"""
import argparse
import gc
import importlib.util
import json
import math
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from common import save_json, set_seed
from moe_caldera import PackedCalderaExperts, PackedQ8Embedding, load_packed_lfm25
from moe_utils import (
    MOE_MODEL_ID,
    apply_adaptive_topk,
    apply_expert_quant_or_caldera,
    load_lfm25_hybrid,
    unwrap_layer,
)
from paired_stats import exact_mcnemar

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
BASELINE_BF16_GB = 15.773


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


def _format_chat_nothink(tok, user_content: str) -> str:
    msgs = [{"role": "user", "content": user_content}]
    try:
        rendered = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            rendered = f"User: {user_content}\nAssistant:"
    except Exception:
        rendered = f"User: {user_content}\nAssistant:"
    # LFM2.5-8B-A1B's Jinja template ignores enable_thinking=False; close empty <think> block directly
    if rendered.endswith("<|im_start|>assistant\n"):
        rendered = rendered + "<think></think>\n"
    return rendered


def _format_chat_standard(tok, user_content: str) -> str:
    msgs = [{"role": "user", "content": user_content}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"User: {user_content}\nAssistant:"


def load_wikitext2_test_chunks(tok, chunk_len: int = 2048, cache_dir: str = "") -> torch.Tensor:
    """Load Salesforce/wikitext wikitext-2-raw-v1 split='test' into BOS-prepended non-overlapping [N, chunk_len] chunks."""
    c_path = os.path.join(cache_dir, f"wikitext2_test_chunks_bos_{chunk_len}.pt") if cache_dir else ""
    if c_path and os.path.exists(c_path):
        chunks = torch.load(c_path, weights_only=True)
        print(f"[WT2] Loaded cached {c_path}: {tuple(chunks.shape)} ({chunks.numel():,} tokens, bos_prepended=True, joiner='')", flush=True)
        return chunks

    print(f"[WT2] Loading Salesforce/wikitext wikitext-2-raw-v1 split='test' (joiner='', bos_prepended=True)...", flush=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    full_text = "".join(ds["text"])
    ids = tok(full_text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    body_len = chunk_len - 1
    n_chunks = ids.numel() // body_len
    body = ids[: n_chunks * body_len].view(n_chunks, body_len)
    bos_id = tok.bos_token_id
    assert bos_id is not None, "Expected non-None bos_token_id for BOS-prepended WT2 chunks"
    bos_col = torch.full((n_chunks, 1), bos_id, dtype=ids.dtype)
    chunks = torch.cat([bos_col, body], dim=1).contiguous()
    if c_path:
        os.makedirs(cache_dir, exist_ok=True)
        torch.save(chunks, c_path)
    print(f"[WT2] Tokenized test split: {ids.numel():,} tokens -> {n_chunks} non-overlapping x ({bos_id} + {body_len}) chunks", flush=True)
    return chunks


@torch.no_grad()
def eval_wt2_ppl_only(model, chunks: torch.Tensor, label: str) -> Dict[str, Any]:
    """Exact FP64-accumulated NLL & Perplexity on non-overlapping WikiText-2 test chunks."""
    t0 = time.time()
    n_chunks, T = chunks.shape
    nll_sum = 0.0
    tok_cnt = 0
    for i in range(n_chunks):
        x = chunks[i : i + 1].to("cuda")
        logits = model(input_ids=x, use_cache=False).logits[:, :-1, :]
        tgt = x[:, 1:]
        # Slice along sequence dimension in 512-token windows to keep FP32 CE peak tiny
        for s in range(0, T - 1, 512):
            e = min(s + 512, T - 1)
            loss_sum = F.cross_entropy(
                logits[:, s:e, :].reshape(-1, logits.shape[-1]).float(),
                tgt[:, s:e].reshape(-1),
                reduction="sum",
            )
            nll_sum += float(loss_sum.double().item())
            tok_cnt += int(e - s)
        if (i + 1) % 35 == 0 or (i + 1) == n_chunks:
            cur_ppl = math.exp(nll_sum / max(tok_cnt, 1))
            print(f"  [WT2-PPL:{label}] {i+1}/{n_chunks} | running PPL={cur_ppl:.4f} ({time.time()-t0:.1f}s)", flush=True)

    mean_nll = nll_sum / max(tok_cnt, 1)
    ppl = math.exp(mean_nll)
    return {
        "chunks": n_chunks,
        "chunk_len": T,
        "tokens_scored": tok_cnt,
        "mean_nll": round(mean_nll, 6),
        "ppl": round(ppl, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def _accum_full_vocab_kld(
    ref_logits: torch.Tensor,
    cand_logits: torch.Tensor,
    tgt_ids: torch.Tensor,
    stats: Dict[str, Any],
    slice_len: int = 256,
) -> None:
    """Exact full-vocabulary (all 128k logits, FP32) KL(P_ref || P_cand), top1_agree, hcTop1, and cand NLL."""
    T_m1 = tgt_ids.shape[1]
    V = ref_logits.shape[-1]
    for s in range(0, T_m1, slice_len):
        e = min(s + slice_len, T_m1)
        rl = ref_logits[0, s:e, :].float()
        cl = cand_logits[0, s:e, :].float()
        tg = tgt_ids[0, s:e]

        lp_r = F.log_softmax(rl, dim=-1)
        lp_c = F.log_softmax(cl, dim=-1)
        p_r = lp_r.exp()

        # Exact full-vocabulary KL divergence per token: sum_v p_r(v) * (log p_r(v) - log p_c(v))
        kl_tok = (p_r * (lp_r - lp_c)).sum(dim=-1).clamp(min=0.0)
        nll_tok = -lp_c.gather(dim=-1, index=tg.unsqueeze(-1)).squeeze(-1)

        r_max_lp, r_top1 = lp_r.max(dim=-1)
        c_top1 = lp_c.argmax(dim=-1)
        agree = (r_top1 == c_top1)
        hc = r_max_lp.exp() >= 0.80

        stats["kl_vals"].append(kl_tok.detach().cpu().numpy().astype(np.float32))
        stats["nll_sum"] += float(nll_tok.double().sum().item())
        stats["tok_cnt"] += int(e - s)
        stats["top1_hits"] += int(agree.sum().item())
        stats["hc_cnt"] += int(hc.sum().item())
        stats["hc_hits"] += int((agree & hc).sum().item())


def _new_kld_stats() -> Dict[str, Any]:
    return {
        "kl_vals": [],
        "nll_sum": 0.0,
        "tok_cnt": 0,
        "top1_hits": 0,
        "hc_cnt": 0,
        "hc_hits": 0,
    }


def _finalize_kld_stats(stats: Dict[str, Any], base_ppl: float, label: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    kls = np.concatenate(stats["kl_vals"], axis=0)
    mean_nll = stats["nll_sum"] / max(stats["tok_cnt"], 1)
    ppl = math.exp(mean_nll)
    out = {
        "label": label,
        "kl_method": "exact_full_vocab_fp32",
        "tokens_scored": int(stats["tok_cnt"]),
        "mean_nll": round(mean_nll, 6),
        "ppl": round(ppl, 4),
        "ppl_ratio_vs_bf16": round(ppl / max(base_ppl, 1e-9), 4),
        "ppl_retention_pct": round(100.0 * base_ppl / max(ppl, 1e-9), 2),
        "mean_kl": round(float(kls.mean()), 5),
        "median_kl": round(float(np.median(kls)), 5),
        "p95_kl": round(float(np.percentile(kls, 95)), 5),
        "p99_kl": round(float(np.percentile(kls, 99)), 5),
        "top1_agree": round(stats["top1_hits"] / max(stats["tok_cnt"], 1), 5),
        "hiconf_top1_agree": round(stats["hc_hits"] / max(stats["hc_cnt"], 1), 5),
        "hiconf_tokens": int(stats["hc_cnt"]),
    }
    if extra:
        out.update(extra)
    return out


def _set_teal_sparsity(model, sparsity: float) -> None:
    for ly in model.model.layers:
        inner = unwrap_layer(ly)
        if hasattr(inner.feed_forward, "experts") and isinstance(inner.feed_forward.experts, PackedCalderaExperts):
            inner.feed_forward.experts.teal_sparsity = sparsity


@torch.no_grad()
def eval_wt2_full_vocab_suite(
    chunks: torch.Tensor,
    base_ppl: float,
    preheal_dir: str,
    clean_dir: str,
    ref_gpu_layers: int = 12,
) -> Dict[str, Any]:
    """Side-by-side exact full-vocab KLD + PPL for preheal, clean, clean+TEAL-30%, clean+AdaTopK(0.85)."""
    print(f"\n[WT2-KLD] Loading m_ref (gpu_layers={ref_gpu_layers}) + packed candidates for exact full-vocab KLD...", flush=True)
    m_ref, _ = load_lfm25_hybrid(MOE_MODEL_ID, gpu_layers=ref_gpu_layers, dtype=torch.bfloat16)

    # First run clean, clean+TEAL-30%, and clean+AdaTopK(0.85) sharing a SINGLE m_ref pass!
    m_clean, _, _ = load_packed_lfm25(clean_dir, device="cuda")
    m_clean.eval()

    # Keep copies of original gate.forward so we can toggle AdaTopK cleanly inside the same chunk pass
    orig_gates = {}
    for li, ly in enumerate(m_clean.model.layers):
        blk = unwrap_layer(ly).feed_forward
        if hasattr(blk, "gate"):
            orig_gates[li] = blk.gate.forward

    st_clean = _new_kld_stats()
    st_teal = _new_kld_stats()
    st_adatk = _new_kld_stats()
    st_ref_check = {"nll_sum": 0.0, "tok_cnt": 0}
    adatk_k_sum = 0.0
    adatk_tok_cnt = 0

    n_chunks, T = chunks.shape
    t0 = time.time()
    for i in range(n_chunks):
        x = chunks[i : i + 1].to("cuda")
        tgt = x[:, 1:]
        ref_logits = m_ref(input_ids=x, use_cache=False).logits[:, :-1, :].detach()

        # Quick sanity check on ref PPL consistency
        for s in range(0, T - 1, 512):
            e = min(s + 512, T - 1)
            st_ref_check["nll_sum"] += float(
                F.cross_entropy(ref_logits[:, s:e, :].reshape(-1, ref_logits.shape[-1]).float(), tgt[:, s:e].reshape(-1), reduction="sum").double().item()
            )
            st_ref_check["tok_cnt"] += int(e - s)

        # 1) clean
        _set_teal_sparsity(m_clean, 0.0)
        for li, fn in orig_gates.items():
            unwrap_layer(m_clean.model.layers[li]).feed_forward.gate.forward = fn
        cl = m_clean(input_ids=x, use_cache=False).logits[:, :-1, :]
        _accum_full_vocab_kld(ref_logits, cl, tgt, st_clean)
        del cl

        # 2) clean + TEAL-30%
        _set_teal_sparsity(m_clean, 0.30)
        cl = m_clean(input_ids=x, use_cache=False).logits[:, :-1, :]
        _accum_full_vocab_kld(ref_logits, cl, tgt, st_teal)
        _set_teal_sparsity(m_clean, 0.0)
        del cl

        # 3) clean + AdaTopK(0.85, min_k=2)
        atk = apply_adaptive_topk(m_clean, tau=0.85, min_k=2)
        cl = m_clean(input_ids=x, use_cache=False).logits[:, :-1, :]
        _accum_full_vocab_kld(ref_logits, cl, tgt, st_adatk)
        # Restore gates immediately after each chunk so closures don't stack!
        for li, fn in orig_gates.items():
            unwrap_layer(m_clean.model.layers[li]).feed_forward.gate.forward = fn
        adatk_k_sum += atk["get_avg_k"]() * (T - 1)
        adatk_tok_cnt += (T - 1)
        del cl, ref_logits

        if (i + 1) % 25 == 0 or (i + 1) == n_chunks:
            elapsed = time.time() - t0
            print(
                f"  [WT2-KLD:clean*] {i+1}/{n_chunks} | clean_KL={np.concatenate(st_clean['kl_vals']).mean():.4f} "
                f"teal_KL={np.concatenate(st_teal['kl_vals']).mean():.4f} "
                f"adatk_KL={np.concatenate(st_adatk['kl_vals']).mean():.4f} ({elapsed:.1f}s)",
                flush=True,
            )

    ref_ppl_check = math.exp(st_ref_check["nll_sum"] / max(st_ref_check["tok_cnt"], 1))
    print(f"  [WT2-KLD] m_ref check PPL={ref_ppl_check:.4f} (standalone={base_ppl:.4f})", flush=True)

    avg_k = round(adatk_k_sum / max(adatk_tok_cnt, 1), 3)
    partial_clean = {
        "lfm25_1t_equiv_clean": _finalize_kld_stats(st_clean, base_ppl, "lfm25_1t_equiv_clean"),
        "lfm25_1t_equiv_clean_teal30": _finalize_kld_stats(st_teal, base_ppl, "lfm25_1t_equiv_clean + TEAL-30%"),
        "lfm25_1t_equiv_clean_adatk85": _finalize_kld_stats(
            st_adatk, base_ppl, "lfm25_1t_equiv_clean + AdaTopK(0.85)", extra={"avg_k": avg_k}
        ),
    }
    print(
        f"  [WT2-KLD:FINAL clean*] clean: PPL={partial_clean['lfm25_1t_equiv_clean']['ppl']:.4f} "
        f"({partial_clean['lfm25_1t_equiv_clean']['ppl_retention_pct']:.2f}%) KL={partial_clean['lfm25_1t_equiv_clean']['mean_kl']:.4f} | "
        f"teal30: PPL={partial_clean['lfm25_1t_equiv_clean_teal30']['ppl']:.4f} KL={partial_clean['lfm25_1t_equiv_clean_teal30']['mean_kl']:.4f} | "
        f"adatk85: PPL={partial_clean['lfm25_1t_equiv_clean_adatk85']['ppl']:.4f} KL={partial_clean['lfm25_1t_equiv_clean_adatk85']['mean_kl']:.4f} avg_k={avg_k}",
        flush=True,
    )
    del m_clean
    _free()

    # Now evaluate preheal (2.204 GiB) against m_ref
    print(f"[WT2-KLD] Running preheal exact full-vocab KLD...", flush=True)
    m_pre, _, _ = load_packed_lfm25(preheal_dir, device="cuda")
    m_pre.eval()
    st_pre = _new_kld_stats()
    t1 = time.time()
    for i in range(n_chunks):
        x = chunks[i : i + 1].to("cuda")
        tgt = x[:, 1:]
        ref_logits = m_ref(input_ids=x, use_cache=False).logits[:, :-1, :].detach()
        cl = m_pre(input_ids=x, use_cache=False).logits[:, :-1, :]
        _accum_full_vocab_kld(ref_logits, cl, tgt, st_pre)
        del cl, ref_logits
        if (i + 1) % 25 == 0 or (i + 1) == n_chunks:
            print(f"  [WT2-KLD:preheal] {i+1}/{n_chunks} | preheal_KL={np.concatenate(st_pre['kl_vals']).mean():.4f} ({time.time()-t1:.1f}s)", flush=True)

    del m_pre, m_ref
    _free()

    return {
        "lfm25_1t_equiv_preheal": _finalize_kld_stats(st_pre, base_ppl, "lfm25_1t_equiv_preheal"),
        **partial_clean,
    }


def eval_unseen_incident_log_fixed(model, tok, target_tokens: int = 2048, n_trials: int = 6) -> Dict[str, Any]:
    """Unseen-format server outage incident log retrieval (enable_thinking=False, max_new_tokens=256)."""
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
    samples = []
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

        log_blob = "\n".join(lines)
        q = f"Review the operational log below and reply ONLY with the exact ticket ID escalated for the Critical outage on service `{svc}`.\n\n{log_blob}"
        prompt = _format_chat_nothink(tok, q)
        inp = tok(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
        raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        ans = _strip_think(raw)
        ok = ticket in ans
        if ok:
            hits += 1
        samples.append({"svc": svc, "ticket": ticket, "ans": ans[:120], "hit": ok})
    acc = round(hits / max(n_trials, 1), 4)
    print(f"  [unseen-incident-log] {hits}/{n_trials} ({100*acc:.1f}%)", flush=True)
    return {"hits": hits, "trials": n_trials, "acc": acc, "samples": samples}


def run_live_suite(model, tok, tag: str) -> Dict[str, Any]:
    print(f"\n[LiveSuite:{tag}] Running standard chat gen (max_new_tokens=256, _strip_think) + 2K NIAH + incident log (64 tok)...", flush=True)
    prompts = {
        "math": "Solve for x: 3x + 7 = 28. Give the final integer.",
        "code": "Write a concise Python function `is_palindrome(s)` ignoring spaces and case.",
        "qa": "In two sentences, explain why ice floats on liquid water.",
    }
    outputs = {}
    for k, q in prompts.items():
        txt = _format_chat_standard(tok, q)
        inp = tok(txt, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id)
        raw = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()
        ans = _strip_think(raw)
        outputs[k] = {"answer": ans, "raw_len_chars": len(raw), "had_think": "<think>" in raw}
        print(f"  [{tag}:gen:{k}] {repr(ans[:160])}", flush=True)

    spec = importlib.util.spec_from_file_location("b04", os.path.join(SRC_DIR, "04_baseline_capabilities.py"))
    b04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b04)
    ni = b04.run_niah_suite(model, tok, lengths=[2048], depths=[0.2, 0.5, 0.8], trials=2)
    unseen = eval_unseen_incident_log_fixed(model, tok, target_tokens=2048, n_trials=6)
    return {
        "generations": outputs,
        "niah_2k": {
            "single_2048": ni["single"]["2048"]["acc"],
            "multikey_4_2048": ni["multikey_4"]["2048"]["acc"],
        },
        "unseen_incident_log_2k": unseen,
    }


def _patch_chat_template_nothink() -> None:
    if getattr(PreTrainedTokenizerBase.apply_chat_template, "_f2_patched", False):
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

    _patched_act._f2_patched = True  # type: ignore[attr-defined]
    PreTrainedTokenizerBase.apply_chat_template = _patched_act


def _extract_lmeval_outcomes(eval_out: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Dict[Any, int]]]:
    """Extract summary accuracies and per-item binary outcomes keyed consistently for exact McNemar."""
    res_map = eval_out.get("results", {})
    samp_map = eval_out.get("samples", {})
    summary: Dict[str, Any] = {}
    outcomes: Dict[str, Dict[Any, int]] = {}

    mc_specs = [
        ("arc_easy", "acc", "acc,none"),
        ("arc_challenge_norm", "acc_norm", "acc_norm,none"),
        ("piqa_norm", "acc_norm", "acc_norm,none"),
        ("winogrande", "acc", "acc,none"),
        ("hellaswag_norm", "acc_norm", "acc_norm,none"),
    ]
    base_name = {
        "arc_easy": "arc_easy",
        "arc_challenge_norm": "arc_challenge",
        "piqa_norm": "piqa",
        "winogrande": "winogrande",
        "hellaswag_norm": "hellaswag",
    }
    for key, s_metric, r_metric in mc_specs:
        tn = base_name[key]
        if tn in res_map:
            v = res_map[tn].get(r_metric, res_map[tn].get(s_metric))
            if v is not None:
                summary[key] = round(float(v), 5)
        if tn in samp_map:
            bucket: Dict[Any, int] = {}
            for row in samp_map[tn]:
                if row.get("filter", "none") != "none":
                    continue
                if s_metric in row:
                    bucket[int(row["doc_id"])] = int(round(float(row[s_metric])))
            if bucket:
                outcomes[key] = bucket

    # MMLU (group summary + union of all 57 subtasks)
    if "mmlu" in res_map:
        v = res_map["mmlu"].get("acc,none", res_map["mmlu"].get("acc"))
        if v is not None:
            summary["mmlu"] = round(float(v), 5)
    mmlu_bucket: Dict[Any, int] = {}
    for tn, rows in samp_map.items():
        if not tn.startswith("mmlu_"):
            continue
        for row in rows:
            if row.get("filter", "none") != "none":
                continue
            if "acc" in row:
                mmlu_bucket[(tn, int(row["doc_id"]))] = int(round(float(row["acc"])))
    if mmlu_bucket:
        outcomes["mmlu"] = mmlu_bucket
        if "mmlu" not in summary:
            summary["mmlu"] = round(float(np.mean(list(mmlu_bucket.values()))), 5)

    # GSM8K (strict-match & flexible-extract)
    if "gsm8k" in res_map:
        for fk, outk in (("exact_match,strict-match", "gsm8k_strict"), ("exact_match,flexible-extract", "gsm8k_flexible")):
            v = res_map["gsm8k"].get(fk)
            if v is not None:
                summary[outk] = round(float(v), 5)
    if "gsm8k" in samp_map:
        gs, gf = {}, {}
        for row in samp_map["gsm8k"]:
            flt = row.get("filter", "")
            val = row.get("exact_match")
            if val is None:
                continue
            if flt == "strict-match":
                gs[int(row["doc_id"])] = int(round(float(val)))
            elif flt == "flexible-extract":
                gf[int(row["doc_id"])] = int(round(float(val)))
        if gs:
            outcomes["gsm8k_strict"] = gs
        if gf:
            outcomes["gsm8k_flexible"] = gf

    return summary, outcomes


def run_inprocess_lmeval(
    model,
    tok,
    tag: str,
    mc_batch_size: int = 32,
    gsm_batch_size: int = 12,
    mc_limit: int = 400,
    hellaswag_limit: int = 300,
    mmlu_limit_per_subj: int = 5,
    gsm8k_limit: int = 60,
) -> Tuple[Dict[str, Any], Dict[str, Dict[Any, int]]]:
    """Run identical seeded lm-eval suite strictly in-process using HFLM(pretrained=model)."""
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    _patch_chat_template_nothink()
    t0 = time.time()
    print(
        f"\n[lm-eval:{tag}] Starting in-process MC(limit={mc_limit}) + HellaSwag({hellaswag_limit}) "
        f"+ MMLU({mmlu_limit_per_subj}/subj) + GSM8K({gsm8k_limit}), mc_bs={mc_batch_size}, gsm_bs={gsm_batch_size}...",
        flush=True,
    )

    def _run_with_bs_fallback(tasks, limit, bs_init, extra_kwargs=None):
        bs = bs_init
        orig_tie = None
        if isinstance(model.model.embed_tokens, PackedQ8Embedding):
            # PackedQ8Embedding/PackedQ8LMHead are already tied by shared object reference
            orig_tie = model.tie_weights
            model.tie_weights = lambda *a, **k: None  # type: ignore[method-assign]
        try:
            while True:
                try:
                    lm_obj = HFLM(pretrained=model, tokenizer=tok, batch_size=bs, max_length=2048)
                    kw = dict(
                        model=lm_obj,
                        tasks=tasks,
                        limit=limit,
                        batch_size=bs,
                        random_seed=42,
                        numpy_random_seed=42,
                        torch_random_seed=42,
                        log_samples=True,
                    )
                    if extra_kwargs:
                        kw.update(extra_kwargs)
                    return lm_eval.simple_evaluate(**kw), bs
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs <= 8:
                        raise
                    bs = max(8, bs // 2)
                    print(f"  [lm-eval:{tag}] OOM on {tasks}, falling back to batch_size={bs}...", flush=True)
        finally:
            if orig_tie is not None:
                model.tie_weights = orig_tie  # type: ignore[method-assign]

    out_mc, used_mc_bs = _run_with_bs_fallback(
        ["arc_easy", "arc_challenge", "piqa", "winogrande"], mc_limit, mc_batch_size
    )
    print(f"  [lm-eval:{tag}] MC core(limit={mc_limit}, bs={used_mc_bs}) done ({time.time()-t0:.1f}s)", flush=True)

    out_hs, _ = _run_with_bs_fallback(["hellaswag"], hellaswag_limit, used_mc_bs)
    print(f"  [lm-eval:{tag}] HellaSwag({hellaswag_limit}) done ({time.time()-t0:.1f}s)", flush=True)

    out_mmlu, _ = _run_with_bs_fallback(["mmlu"], mmlu_limit_per_subj, used_mc_bs)
    print(f"  [lm-eval:{tag}] MMLU({mmlu_limit_per_subj}/subj) done ({time.time()-t0:.1f}s)", flush=True)

    out_gsm, used_gsm_bs = _run_with_bs_fallback(
        ["gsm8k"],
        gsm8k_limit,
        gsm_batch_size,
        extra_kwargs={
            "num_fewshot": 0,
            "apply_chat_template": True,
            "gen_kwargs": {"max_gen_toks": 256},
        },
    )
    print(f"  [lm-eval:{tag}] GSM8K(0-shot, limit={gsm8k_limit}, bs={used_gsm_bs}) done ({time.time()-t0:.1f}s)", flush=True)

    merged_res: Dict[str, Any] = {}
    merged_samp: Dict[str, Any] = {}
    for blob in (out_mc, out_hs, out_mmlu, out_gsm):
        merged_res.update(blob.get("results", {}))
        merged_samp.update(blob.get("samples", {}))

    summary, outcomes = _extract_lmeval_outcomes({"results": merged_res, "samples": merged_samp})
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    summary["used_mc_batch_size"] = used_mc_bs
    summary["used_gsm_batch_size"] = used_gsm_bs
    print(f"  [lm-eval:{tag}] SUMMARY: {summary}", flush=True)
    return summary, outcomes


def compute_paired_table(base_out: Dict[str, Dict[Any, int]], comp_out: Dict[str, Dict[Any, int]]) -> Dict[str, Any]:
    paired: Dict[str, Any] = {}
    for key in sorted(set(base_out.keys()) & set(comp_out.keys())):
        common_keys = sorted(set(base_out[key].keys()) & set(comp_out[key].keys()))
        if not common_keys:
            continue
        b_arr = [base_out[key][k] for k in common_keys]
        c_arr = [comp_out[key][k] for k in common_keys]
        paired[key] = exact_mcnemar(b_arr, c_arr)
    return paired


def _write_markdown_report(res: Dict[str, Any], md_path: str) -> None:
    wt2 = res.get("wt2_test", {})
    ppl_tbl = wt2.get("ppl_all", {})
    kld_tbl = wt2.get("full_vocab_kld", {})
    live = res.get("live_suite", {})
    lm_b = res.get("lmeval", {}).get("bf16_baseline", {})
    lm_c = res.get("lmeval", {}).get("lfm25_1t_equiv_clean", {})
    paired = res.get("lmeval", {}).get("paired_mcnemar", {})

    lines = [
        "# Stage F2: EXL3/FITQ `WikiText-2` Test Scorecard & Paired `lm-eval` (`LiquidAI/LFM2.5-8B-A1B`)",
        "",
        "> **Zero-Leakage & EXL3/FITQ Standard:** All Stage F1-Clean calibration/healing used pure-generic text ONLY (`60% FineWeb-Edu`, `25%` Python code, `15% UltraChat SFT`; zero `gsm8k`, zero passkeys). Below uses `Salesforce/wikitext` `wikitext-2-raw-v1` **`split=\"test\"`**, non-overlapping **`2048`-token chunks**, exact FP64-accumulated NLL, and **exact full-vocabulary (`128,000`-logit FP32) KLD**.",
        "",
        "## 1. EXL3 / FITQ `WikiText-2` Test Scorecard",
        "",
        "| Variant | Size (GiB) | Ratio vs BF16 | Test PPL | PPL Ratio | PPL Retention % | Exact Full-Vocab Mean KLD | P99 KLD | Top-1 Agree | hcTop1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows_meta = [
        ("bf16_baseline", "BF16 Baseline", 15.773),
        ("pure_w4_g128", "Pure W4_g128 (zero surgery)", 5.060),
        ("pure_w2_g64", "Pure W2_g64 (zero surgery)", None),
        ("lfm25_1t_equiv_preheal", "1T-Equiv Pre-Heal (GPTQ-2b+AW)", 2.204),
        ("lfm25_1t_equiv_clean", "**1T-Equiv Clean Healed (disk)**", 1.964),
        ("lfm25_1t_equiv_clean_teal30", "1T-Equiv Clean + TEAL-30%", 1.964),
        ("lfm25_1t_equiv_clean_adatk85", "1T-Equiv Clean + AdaTopK(0.85)", 1.964),
    ]
    base_ppl = ppl_tbl.get("bf16_baseline", {}).get("ppl", 1.0)
    for key, label, sz in rows_meta:
        pinfo = ppl_tbl.get(key)
        kinfo = kld_tbl.get(key)
        if pinfo is None and kinfo is None:
            continue
        ppl = pinfo["ppl"] if pinfo else kinfo["ppl"]
        pr = ppl / max(base_ppl, 1e-9)
        pret = 100.0 * base_ppl / max(ppl, 1e-9)
        sz_val = sz if sz is not None else (pinfo.get("packed_gb") if pinfo else None)
        sz_s = f"{sz_val:.3f}" if sz_val is not None else "-"
        rat_s = f"{BASELINE_BF16_GB / sz_val:.2f}x" if sz_val else "-"
        if kinfo:
            kl_s = f"{kinfo['mean_kl']:.4f}"
            p99_s = f"{kinfo['p99_kl']:.3f}"
            t1_s = f"{100*kinfo['top1_agree']:.2f}%"
            hc_s = f"{100*kinfo['hiconf_top1_agree']:.2f}%"
        else:
            kl_s = p99_s = t1_s = hc_s = "-"
        lines.append(f"| {label} | {sz_s} | {rat_s} | {ppl:.4f} | {pr:.4f}x | {pret:.2f}% | {kl_s} | {p99_s} | {t1_s} | {hc_s} |")

    lines += [
        "",
        "## 2. Live Retrieval & Fixed Generation (`enable_thinking=False`, `max_new_tokens=256`)",
        "",
        "| Benchmark | BF16 Baseline (`15.773 GiB`) | 1T-Equiv Clean (`1.964 GiB`, `8.03x`) |",
        "|---|---:|---:|",
    ]
    lb = live.get("bf16_baseline", {})
    lc = live.get("lfm25_1t_equiv_clean", {})
    if lb and lc:
        lines.append(f"| Single-Key NIAH (2K) | {100*lb['niah_2k']['single_2048']:.1f}% | {100*lc['niah_2k']['single_2048']:.1f}% |")
        lines.append(f"| 4-Key NIAH (2K) | {100*lb['niah_2k']['multikey_4_2048']:.1f}% | {100*lc['niah_2k']['multikey_4_2048']:.1f}% |")
        ub = lb["unseen_incident_log_2k"]
        uc = lc["unseen_incident_log_2k"]
        lines.append(f"| Unseen-Format Incident Log (2K) | {ub['hits']}/{ub['trials']} ({100*ub['acc']:.1f}%) | {uc['hits']}/{uc['trials']} ({100*uc['acc']:.1f}%) |")

    lines += [
        "",
        "## 3. Paired `lm-eval` Scorecard (In-Process `HFLM`, Seed=42, 0-shot GSM8K)",
        "",
        "| Task | N | BF16 Baseline | 1T-Equiv Clean (`1.964 GiB`) | Delta (pp) | 95% CI (pp) | McNemar p |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task_k in ("arc_easy", "arc_challenge_norm", "piqa_norm", "winogrande", "hellaswag_norm", "mmlu", "gsm8k_strict", "gsm8k_flexible"):
        pt = paired.get(task_k)
        if pt:
            star = "*" if pt["mcnemar_p"] < 0.05 else ""
            lines.append(
                f"| `{task_k}` | {pt['n']} | {100*pt['base_acc']:.2f}% | {100*pt['comp_acc']:.2f}% | "
                f"{100*pt['delta']:+.2f} | [{100*pt['ci95_lo']:+.2f}, {100*pt['ci95_hi']:+.2f}] | {pt['mcnemar_p']:.3g}{star} |"
            )
        elif task_k in lm_b or task_k in lm_c:
            vb = f"{100*lm_b[task_k]:.2f}%" if task_k in lm_b else "-"
            vc = f"{100*lm_c[task_k]:.2f}%" if task_k in lm_c else "-"
            lines.append(f"| `{task_k}` | - | {vb} | {vc} | - | - | - |")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[saved] {md_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preheal-dir", default=os.path.join(PROJ_DIR, "models", "lfm25-1t-equiv-preheal"))
    parser.add_argument("--clean-dir", default=os.path.join(PROJ_DIR, "models", "lfm25-1t-equiv-clean"))
    parser.add_argument("--cache-dir", default=os.path.join(PROJ_DIR, "cache"))
    parser.add_argument("--out-dir", default=os.path.join(PROJ_DIR, "results", "phase5_moe"))
    parser.add_argument("--chunk-len", type=int, default=2048)
    parser.add_argument("--ref-gpu-layers", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-lmeval", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)
    t_all = time.time()
    json_path = os.path.join(args.out_dir, "14_stage_f2_exl3_and_lmeval.json")
    md_path = os.path.join(args.out_dir, "14_stage_f2_report.md")

    tok = AutoTokenizer.from_pretrained(MOE_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    if args.resume and os.path.exists(json_path):
        print(f"[Resume] Loading existing {json_path}", flush=True)
        with open(json_path, "r", encoding="utf-8") as f:
            res = json.load(f)
    else:
        res = {
            "model": MOE_MODEL_ID,
            "zero_leakage_generic_corpus": True,
            "eval_standard": "EXL3/FITQ WikiText-2 raw test split, BOS-prepended non-overlapping chunks, exact full-vocab FP32 KLD",
            "chunk_len": args.chunk_len,
            "wt2_joiner": "empty",
            "wt2_bos_prepended": True,
            "wt2_test": {"ppl_all": {}, "full_vocab_kld": {}},
            "live_suite": {},
            "lmeval": {
                "mc_limit": 400,
                "hellaswag_limit": 300,
                "mmlu_limit_per_subj": 5,
                "gsm8k_limit": 60,
            },
        }

    chunks = load_wikitext2_test_chunks(tok, chunk_len=args.chunk_len, cache_dir=args.cache_dir)

    base_out_cache = os.path.join(args.cache_dir, "f2_lmeval_outcomes_bf16.json")
    clean_out_cache = os.path.join(args.cache_dir, "f2_lmeval_outcomes_clean.json")

    def _save_outcomes(path: str, oc: Dict[str, Dict[Any, int]]) -> None:
        ser = {k: {json.dumps(ik): iv for ik, iv in v.items()} for k, v in oc.items()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(ser, f)

    def _load_outcomes(path: str) -> Dict[str, Dict[Any, int]]:
        raw = json.load(open(path, encoding="utf-8"))
        out = {}
        for k, v in raw.items():
            out[k] = {(tuple(json.loads(ik)) if isinstance(json.loads(ik), list) else json.loads(ik)): iv for ik, iv in v.items()}
        return out

    # ---------------- PART 1A: BF16 BASELINE (WT2 PPL + LIVE SUITE) ----------------
    print("\n================ PART 1A: BF16 BASELINE (WT2 TEST PPL + LIVE SUITE) ================", flush=True)
    need_base_ppl = "bf16_baseline" not in res["wt2_test"]["ppl_all"]
    need_base_live = "bf16_baseline" not in res["live_suite"]
    need_base_lm = (not args.skip_lmeval) and ("bf16_baseline" not in res["lmeval"] or not os.path.exists(base_out_cache))
    need_w4_ppl = "pure_w4_g128" not in res["wt2_test"]["ppl_all"]
    need_w2_ppl = "pure_w2_g64" not in res["wt2_test"]["ppl_all"]

    base_outcomes: Dict[str, Dict[Any, int]] = {}
    if need_base_ppl or need_base_live or need_w4_ppl:
        m_base, tok_base = load_lfm25_hybrid(MOE_MODEL_ID, gpu_layers=20, dtype=torch.bfloat16)
        if need_base_ppl:
            p_base = eval_wt2_ppl_only(m_base, chunks, "bf16_baseline")
            p_base["packed_gb"] = BASELINE_BF16_GB
            res["wt2_test"]["ppl_all"]["bf16_baseline"] = p_base
            save_json(res, json_path)
        else:
            p_base = res["wt2_test"]["ppl_all"]["bf16_baseline"]
            print(f"[Resume] Skipping bf16_baseline WT2 PPL (cached: {p_base['ppl']})", flush=True)

        if need_base_live:
            res["live_suite"]["bf16_baseline"] = run_live_suite(m_base, tok_base, "bf16_baseline")
            save_json(res, json_path)

        # ---------------- PART 1B: PURE-QUANT ZERO-SURGERY CONTROLS (WT2 TEST PPL) ----------------
        if need_w4_ppl:
            print("\n================ PART 1B: PURE W4_g128 CONTROL (WT2 TEST PPL) ================", flush=True)
            q_w4_info = apply_expert_quant_or_caldera(m_base, mode="w4_g128", baseline_bf16_gb=BASELINE_BF16_GB)
            p_w4 = eval_wt2_ppl_only(m_base, chunks, "pure_w4_g128")
            p_w4.update({"packed_gb": q_w4_info["packed_gb"], "experts_eff_bpw": q_w4_info["experts_eff_bpw"]})
            res["wt2_test"]["ppl_all"]["pure_w4_g128"] = p_w4
            save_json(res, json_path)
        del m_base
        _free()
    else:
        p_base = res["wt2_test"]["ppl_all"]["bf16_baseline"]

    if need_w2_ppl:
        print("\n================ PART 1B: PURE W2_g64 CONTROL (WT2 TEST PPL) ================", flush=True)
        m_w2, _ = load_lfm25_hybrid(MOE_MODEL_ID, gpu_layers=20, dtype=torch.bfloat16)
        q_w2_info = apply_expert_quant_or_caldera(m_w2, mode="w2_g64", baseline_bf16_gb=BASELINE_BF16_GB)
        p_w2 = eval_wt2_ppl_only(m_w2, chunks, "pure_w2_g64")
        p_w2.update({"packed_gb": q_w2_info["packed_gb"], "experts_eff_bpw": q_w2_info["experts_eff_bpw"]})
        res["wt2_test"]["ppl_all"]["pure_w2_g64"] = p_w2
        save_json(res, json_path)
        del m_w2
        _free()

    # ---------------- PART 1C: EXACT FULL-VOCAB WIKITEXT-2 TEST KLD (PACKED VARIANTS) ----------------
    if len(res["wt2_test"]["full_vocab_kld"]) < 4:
        print("\n================ PART 1C: EXACT FULL-VOCAB WIKITEXT-2 TEST KLD SUITE ================", flush=True)
        kld_suite = eval_wt2_full_vocab_suite(
            chunks=chunks,
            base_ppl=p_base["ppl"],
            preheal_dir=args.preheal_dir,
            clean_dir=args.clean_dir,
            ref_gpu_layers=args.ref_gpu_layers,
        )
        res["wt2_test"]["full_vocab_kld"] = kld_suite
        for k, v in kld_suite.items():
            res["wt2_test"]["ppl_all"][k] = {
                "chunks": int(chunks.shape[0]),
                "chunk_len": args.chunk_len,
                "tokens_scored": v["tokens_scored"],
                "mean_nll": v["mean_nll"],
                "ppl": v["ppl"],
                "packed_gb": 2.204 if k == "lfm25_1t_equiv_preheal" else 1.964,
            }
        save_json(res, json_path)

    # ---------------- PART 2: PACKED 1.964 GiB CLEAN (LIVE SUITE + LM-EVAL) ----------------
    need_clean_live = "lfm25_1t_equiv_clean" not in res["live_suite"]
    need_clean_lm = (not args.skip_lmeval) and ("lfm25_1t_equiv_clean" not in res["lmeval"] or not os.path.exists(clean_out_cache))
    clean_outcomes: Dict[str, Dict[Any, int]] = {}
    if need_clean_live or need_clean_lm:
        print("\n================ PART 2: PACKED 1.964 GiB CLEAN (LIVE SUITE + LM-EVAL) ================", flush=True)
        m_clean, tok_clean, _ = load_packed_lfm25(args.clean_dir, device="cuda")
        m_clean.eval()
        if need_clean_live:
            res["live_suite"]["lfm25_1t_equiv_clean"] = run_live_suite(m_clean, tok_clean, "lfm25_1t_equiv_clean")
            save_json(res, json_path)
        if need_clean_lm:
            lm_sum_c, clean_outcomes = run_inprocess_lmeval(
                m_clean, tok_clean, "lfm25_1t_equiv_clean", mc_batch_size=32, gsm_batch_size=30,
                mc_limit=400, hellaswag_limit=300, mmlu_limit_per_subj=5, gsm8k_limit=60,
            )
            res["lmeval"]["lfm25_1t_equiv_clean"] = lm_sum_c
            _save_outcomes(clean_out_cache, clean_outcomes)
            save_json(res, json_path)
        del m_clean
        _free()
    elif not args.skip_lmeval and os.path.exists(clean_out_cache):
        clean_outcomes = _load_outcomes(clean_out_cache)

    # ---------------- PART 3: BF16 BASELINE LM-EVAL (PAIRED, SAFE gpu_layers=16, 0-shot GSM8K) ----------------
    if need_base_lm:
        print("\n================ PART 3: BF16 BASELINE LM-EVAL (gpu_layers=16, 0-shot GSM8K) ================", flush=True)
        m_base_lm, tok_base_lm = load_lfm25_hybrid(MOE_MODEL_ID, gpu_layers=16, dtype=torch.bfloat16)
        lm_sum_b, base_outcomes = run_inprocess_lmeval(
            m_base_lm, tok_base_lm, "bf16_baseline", mc_batch_size=32, gsm_batch_size=15,
            mc_limit=400, hellaswag_limit=300, mmlu_limit_per_subj=5, gsm8k_limit=60,
        )
        res["lmeval"]["bf16_baseline"] = lm_sum_b
        _save_outcomes(base_out_cache, base_outcomes)
        del m_base_lm
        _free()
    elif not args.skip_lmeval and os.path.exists(base_out_cache):
        base_outcomes = _load_outcomes(base_out_cache)

    if not args.skip_lmeval and base_outcomes and clean_outcomes:
        res["lmeval"]["paired_mcnemar"] = compute_paired_table(base_outcomes, clean_outcomes)
        save_json(res, json_path)

    res["total_elapsed_sec"] = round(time.time() - t_all, 1)
    save_json(res, json_path)
    _write_markdown_report(res, md_path)
    print(f"\n[DONE] Stage F2 complete in {res['total_elapsed_sec']}s -> {json_path}", flush=True)


if __name__ == "__main__":
    main()
