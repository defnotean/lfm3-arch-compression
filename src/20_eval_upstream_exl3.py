"""Exact Apples-to-Apples Evaluation Harness for Real Upstream ExLlamaV3 (EXL3) Checkpoints.

Runs inside D:\\lfm3-upstream\\venv-exl3 (Python 3.12 + torch 2.11+cu128 + exllamav3 v1.7.6).
Evaluates an upstream EXL3 checkpoint on LiquidAI/LFM2.5-8B-A1B using the IDENTICAL metrics,
seeds, datasets, chat-template (<think></think>) patch, and exact 128,000-logit FP32 KLD formula
as src/16_lfm25_beat_exl3_showdown.py and src/19_lfm25_cleanroom_zerodrop.py.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from common import save_json, set_seed
from moe_utils import MOE_MODEL_ID, load_lfm25_hybrid
from paired_stats import exact_mcnemar

from exllamav3 import Cache, Config, Model

# Minimal pure-Python helpers copied/imported without touching main .venv
import random
import re
from transformers.tokenization_utils_base import PreTrainedTokenizerBase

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


def _load_outcomes(path: str) -> Dict[str, Dict[Any, int]]:
    raw = json.load(open(path, encoding="utf-8"))
    out = {}
    for k, v in raw.items():
        out[k] = {
            (tuple(json.loads(ik)) if isinstance(json.loads(ik), list) else json.loads(ik)): iv
            for ik, iv in v.items()
        }
    return out


def _paired_dict(a_out: Dict[str, Dict[Any, int]], b_out: Dict[str, Dict[Any, int]]) -> Dict[str, Any]:
    res = {}
    for k in sorted(set(a_out.keys()) & set(b_out.keys())):
        cks = sorted(set(a_out[k].keys()) & set(b_out[k].keys()))
        if cks:
            res[k] = exact_mcnemar([a_out[k][i] for i in cks], [b_out[k][i] for i in cks])
    return res


def _dir_safetensors_bytes(model_dir: str) -> int:
    total = 0
    for fn in os.listdir(model_dir):
        if fn.endswith(".safetensors"):
            total += os.path.getsize(os.path.join(model_dir, fn))
    return total


def _exl3_forward_logits(model: Model, input_ids_cpu_or_gpu: torch.Tensor) -> torch.Tensor:
    """Stateless single-sequence forward pass with ZERO recurrent-state leakage."""
    ids = input_ids_cpu_or_gpu.detach().to(device="cpu", dtype=torch.long)
    logits = model.forward(input_ids=ids, params={"attn_mode": "flash_attn_nc"})
    return logits


def _exl3_greedy_generate(
    model: Model,
    cache: Cache,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_ids: set[int],
    stop_strings: List[str] | None = None,
    tok=None,
) -> torch.Tensor:
    """Greedy decode using native ExLlamaV3 Cache with clean per-request ShortConv state."""
    assert input_ids.shape[0] == 1, "Only B=1 supported in exact cache adapter"
    seq_len = input_ids.shape[1]
    max_cap = cache.max_num_tokens
    if seq_len >= max_cap:
        input_ids = input_ids[:, -(max_cap - max_new_tokens - 1) :]
        seq_len = input_ids.shape[1]
    ids_cpu = input_ids.detach().to(device="cpu", dtype=torch.long)
    need_len = min(max_cap, seq_len + max_new_tokens + 16)
    bs_len = min(max_cap, max(256, ((need_len + 255) // 256) * 256))
    bs_tuple = (1, bs_len)
    rec_states = None
    generated: List[int] = []
    try:
        if seq_len > 1:
            p_pre = {
                "attn_mode": "flash_attn",
                "cache": cache,
                "past_len": 0,
                "batch_shape": bs_tuple,
            }
            model.prefill(input_ids=ids_cpu[:, :-1], params=p_pre)
            rec_states = p_pre.get("recurrent_states")
            last_tok = ids_cpu[:, -1:]
            past_len = seq_len - 1
        else:
            last_tok = ids_cpu
            past_len = 0

        text_acc = ""
        for _ in range(max_new_tokens):
            if past_len >= max_cap - 1:
                break
            p_step = {
                "attn_mode": "flash_attn",
                "cache": cache,
                "past_len": past_len,
                "batch_shape": bs_tuple,
            }
            if rec_states is not None:
                p_step["recurrent_states"] = rec_states
            logits = model.forward(input_ids=last_tok, params=p_step)
            if rec_states is None:
                rec_states = p_step.get("recurrent_states")
            nxt_id = int(torch.argmax(logits[0, -1, :]).item())
            generated.append(nxt_id)
            if nxt_id in eos_ids:
                break
            if stop_strings and tok is not None:
                text_acc = tok.decode(generated, skip_special_tokens=False)
                if any(s and s in text_acc for s in stop_strings):
                    break
            last_tok = torch.tensor([[nxt_id]], dtype=torch.long)
            past_len += 1
    finally:
        if rec_states:
            for rs in rec_states:
                rs.free()

    if generated:
        gen_t = torch.tensor([generated], dtype=torch.long, device=input_ids.device)
        return torch.cat([input_ids, gen_t], dim=-1)
    return input_ids


class ExLlamaV3GenAdapter:
    """Minimal duck-typed .generate() wrapper for run_niah_suite & _eval_unseen_incident_log."""

    def __init__(self, model: Model, tok, cache: Cache):
        self.model = model
        self.tok = tok
        self.cache = cache
        self.eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
        for t in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(t)
            if isinstance(tid, int) and tid >= 0:
                self.eos_ids.add(tid)

    def generate(self, input_ids: torch.Tensor, attention_mask=None, max_new_tokens: int = 64, do_sample: bool = False, pad_token_id=None, **kwargs) -> torch.Tensor:
        return _exl3_greedy_generate(self.model, self.cache, input_ids, max_new_tokens=max_new_tokens, eos_ids=self.eos_ids, tok=self.tok)


def _run_sanity_checks(model: Model, tok, cache: Cache, chunks: torch.Tensor, ref_gpu_layers: int, min_cos: float = 0.96) -> Dict[str, Any]:
    print("\n[Self-Test] Verifying ShortConv state isolation, BF16 cosine sim, finite logits, and greedy decode...", flush=True)
    c0 = chunks[0:1, :256]
    c1 = chunks[1:2, :256]
    # Run c0 then c1 stateless
    _ = _exl3_forward_logits(model, c0)
    l1_after = _exl3_forward_logits(model, c1).float().cpu()
    # Run c1 standalone
    l1_solo = _exl3_forward_logits(model, c1).float().cpu()
    assert torch.isfinite(l1_after).all(), "Non-finite EXL3 logits detected!"
    iso_diff = float((l1_after - l1_solo).abs().max().item())
    print(f"  [Self-Test] ShortConv stateless isolation max_abs_diff = {iso_diff:.3e}", flush=True)
    assert iso_diff < 1e-4, f"ShortConv state leakage detected: max_abs_diff={iso_diff}"

    # Check cosine similarity vs BF16 reference on chunks[0:1, :64]
    c_short = chunks[0:1, :64]
    l_exl = _exl3_forward_logits(model, c_short).float().cpu()
    m_ref, _ = load_lfm25_hybrid(MOE_MODEL_ID, gpu_layers=ref_gpu_layers, dtype=torch.bfloat16)
    with torch.no_grad():
        l_ref = m_ref(input_ids=c_short.to("cuda"), use_cache=False).logits.float().cpu()
    del m_ref
    _free()
    cos_sim = float(F.cosine_similarity(l_exl.reshape(-1, l_exl.shape[-1]), l_ref.reshape(-1, l_ref.shape[-1]), dim=-1).mean().item())
    print(f"  [Self-Test] Mean logit cosine sim vs BF16 (64 tok) = {cos_sim:.5f}", flush=True)
    assert cos_sim > min_cos, f"Suspiciously low logit cosine sim vs BF16: {cos_sim} (min_cos={min_cos})"

    # Short greedy decode test
    adapter = ExLlamaV3GenAdapter(model, tok, cache=cache)
    prompt = _format_chat_nothink(tok, "Solve for x: 3x + 7 = 28. Give the final integer.")
    inp = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
    out = adapter.generate(inp, max_new_tokens=64, do_sample=False)
    gen_txt = _strip_think(tok.decode(out[0][inp.shape[1] :], skip_special_tokens=True).strip())
    print(f"  [Self-Test] Greedy decode (math): {repr(gen_txt[:160])}", flush=True)
    del adapter
    _free()
    return {"shortconv_isolation_max_abs_diff": iso_diff, "logit_cosine_vs_bf16_64tok": round(cos_sim, 5), "sample_math_gen": gen_txt[:200]}


def _bench_exl3_speed(model: Model, cache: Cache, T_gen: int = 128, prefill_len: int = 2048) -> Dict[str, Any]:
    _free()
    w_mb = round(torch.cuda.memory_allocated() / (1024**2), 1)
    cap_p = cache.max_num_tokens
    prompt_p = torch.randint(1000, 50000, (1, prefill_len), dtype=torch.long)
    prompt_d = torch.randint(1000, 50000, (1, 256), dtype=torch.long)

    prefill_tps = []
    decode_tps = []
    bs_p = (1, cap_p)
    for it in range(4):
        p_pre = {"attn_mode": "flash_attn", "cache": cache, "past_len": 0, "batch_shape": bs_p}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.prefill(input_ids=prompt_p, params=p_pre)
        torch.cuda.synchronize()
        dt_p = time.perf_counter() - t0
        rs = p_pre.get("recurrent_states")
        if rs:
            for r in rs:
                r.free()
        if it >= 1:
            prefill_tps.append(prefill_len / max(dt_p, 1e-6))

    bs_d = (1, ((256 + T_gen + 64 + 255) // 256) * 256)
    for it in range(4):
        p_pre = {"attn_mode": "flash_attn", "cache": cache, "past_len": 0, "batch_shape": bs_d}
        model.prefill(input_ids=prompt_d[:, :-1], params=p_pre)
        rs = p_pre.get("recurrent_states")
        last_tok = prompt_d[:, -1:]
        past = 255
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(T_gen):
            p_st = {"attn_mode": "flash_attn", "cache": cache, "past_len": past, "batch_shape": bs_d}
            if rs is not None:
                p_st["recurrent_states"] = rs
            logits = model.forward(input_ids=last_tok, params=p_st)
            if rs is None:
                rs = p_st.get("recurrent_states")
            nxt = int(torch.argmax(logits[0, -1, :]).item())
            last_tok = torch.tensor([[nxt]], dtype=torch.long)
            past += 1
        torch.cuda.synchronize()
        dt_d = time.perf_counter() - t0
        if rs:
            for r in rs:
                r.free()
        if it >= 1:
            decode_tps.append(T_gen / max(dt_d, 1e-6))

    out = {
        "weights_vram_mb": w_mb,
        "b1_decode_tok_s": round(float(np.median(decode_tps)), 2),
        "b1_prefill_2048_tok_s": round(float(np.median(prefill_tps)), 1),
    }
    print(f"[Speed] VRAM={w_mb:.1f} MB | native EXL3 B=1 decode={out['b1_decode_tok_s']:.2f} tok/s | 2048-tok prefill={out['b1_prefill_2048_tok_s']:.1f} tok/s", flush=True)
    return out


@torch.no_grad()
def _eval_wt2_exact(model: Model, chunks: torch.Tensor, tag: str, ref_gpu_layers: int) -> Dict[str, Any]:
    print(f"\n[WT2-KLD:{tag}] Loading m_ref (gpu_layers={ref_gpu_layers}) for exact 128k full-vocab FP32 KLD...", flush=True)
    m_ref, _ = load_lfm25_hybrid(MOE_MODEL_ID, gpu_layers=ref_gpu_layers, dtype=torch.bfloat16)

    kls_all: List[np.ndarray] = []
    nll_sum = 0.0
    cnt = 0
    t1 = 0
    hc = 0
    hc_hit = 0
    n_c, T = chunks.shape
    t0 = time.time()

    for i in range(n_c):
        x = chunks[i : i + 1]
        tgt = x[:, 1:].to("cuda")
        rl = m_ref(input_ids=x.to("cuda"), use_cache=False).logits[:, :-1, :].detach()
        cl = _exl3_forward_logits(model, x)[:, :-1, :].to("cuda")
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

    del m_ref
    _free()
    kls = np.concatenate(kls_all, axis=0)
    mn = nll_sum / max(cnt, 1)
    ppl = math.exp(mn)
    res = {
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
    print(f"  [WT2-KLD:{tag} FINAL] PPL={ppl:.4f} ({res['base']['ppl_retention_pct']:.2f}%) KL={res['base']['mean_kl']:.5f} hcTop1={100*res['base']['hiconf_top1_agree']:.2f}%", flush=True)
    return res


def _eval_unseen_incident_log(adapter: ExLlamaV3GenAdapter, tok, target_tokens: int = 2048, n_trials: int = 6) -> Dict[str, Any]:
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
        inp = tok(_format_chat_nothink(tok, q), add_special_tokens=False, return_tensors="pt")["input_ids"]
        out = adapter.generate(inp, max_new_tokens=64, do_sample=False)
        ans = _strip_think(tok.decode(out[0][inp.shape[1] :], skip_special_tokens=True).strip())
        if ticket in ans:
            hits += 1
    return {"hits": hits, "trials": n_trials, "acc": round(hits / max(n_trials, 1), 4)}


def _run_live_suite(model: Model, tok, cache: Cache, tag: str) -> Dict[str, Any]:
    _patch_chat_template_nothink()
    adapter = ExLlamaV3GenAdapter(model, tok, cache=cache)
    prompts = {
        "math": "Solve for x: 3x + 7 = 28. Give the final integer.",
        "code": "Write a concise Python function `is_palindrome(s)` ignoring spaces and case.",
        "qa": "In two sentences, explain why ice floats on liquid water.",
    }
    gens = {}
    for k, q in prompts.items():
        inp = tok(_format_chat_standard(tok, q), add_special_tokens=False, return_tensors="pt")["input_ids"]
        out = adapter.generate(inp, max_new_tokens=256, do_sample=False)
        raw = tok.decode(out[0][inp.shape[1] :], skip_special_tokens=True).strip()
        gens[k] = {"answer": _strip_think(raw), "had_think": "<think>" in raw}
        print(f"  [{tag}:gen:{k}] {repr(gens[k]['answer'][:140])}", flush=True)

    spec = importlib.util.spec_from_file_location("b04", os.path.join(SRC_DIR, "04_baseline_capabilities.py"))
    b04 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b04)
    ni = b04.run_niah_suite(adapter, tok, lengths=[2048], depths=[0.2, 0.5, 0.8], trials=2)
    inc = _eval_unseen_incident_log(adapter, tok, target_tokens=2048, n_trials=6)
    print(f"  [{tag}:niah] single_2048={100*ni['single']['2048']['acc']:.1f}% multikey_4_2048={100*ni['multikey_4']['2048']['acc']:.1f}% | unseen-log={inc['hits']}/{inc['trials']}", flush=True)
    del adapter
    _free()
    return {
        "generations": gens,
        "niah_2k": {"single_2048": ni["single"]["2048"]["acc"], "multikey_4_2048": ni["multikey_4"]["2048"]["acc"]},
        "unseen_incident_log_2k": inc,
    }


def _build_exl3_lmeval_class():
    from lm_eval.api.model import LM

    class ExLlamaV3LM(LM):
        def __init__(self, model: Model, tok, cache: Cache, max_length: int = 2048):
            super().__init__()
            self.model = model
            self.tok = tok
            self._max_length = max_length
            self.cache = cache
            self.eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
            for t in ("<|im_end|>", "<|endoftext|>"):
                tid = tok.convert_tokens_to_ids(t)
                if isinstance(tid, int) and tid >= 0:
                    self.eos_ids.add(tid)

        @property
        def eot_token_id(self) -> int:
            return int(self.tok.eos_token_id)

        @property
        def max_length(self) -> int:
            return self._max_length

        @property
        def batch_size(self) -> int:
            return 1

        @property
        def device(self) -> str:
            return "cuda"

        @property
        def tokenizer_name(self) -> str:
            return getattr(self.tok, "name_or_path", "lfm25")

        def tok_encode(self, string: str, left_truncate_len=None, add_special_tokens=None) -> List[int]:
            if add_special_tokens is None:
                add_special_tokens = True
            ids = self.tok.encode(string, add_special_tokens=add_special_tokens)
            if left_truncate_len:
                ids = ids[-left_truncate_len:]
            return ids

        def tok_decode(self, tokens, skip_special_tokens: bool = True) -> str:
            return self.tok.decode(tokens, skip_special_tokens=skip_special_tokens)

        def apply_chat_template(self, chat_history: List[Dict[str, str]], add_generation_prompt: bool = True) -> str:
            return self.tok.apply_chat_template(chat_history, tokenize=False, add_generation_prompt=add_generation_prompt)

        def _encode_pair(self, context: str, continuation: str) -> Tuple[List[int], List[int]]:
            # Match HFLM._encode_pair behavior exactly!
            n_spaces = len(context) - len(context.rstrip())
            if n_spaces > 0:
                continuation = context[-n_spaces:] + continuation
                context = context[:-n_spaces]
            if context == "":
                cont_enc = self.tok.encode(continuation, add_special_tokens=False)
                bos = [self.tok.bos_token_id] if self.tok.bos_token_id is not None else []
                return bos, cont_enc
            whole_enc = self.tok.encode(context + continuation, add_special_tokens=False)
            context_enc = self.tok.encode(context, add_special_tokens=False)
            cont_enc = whole_enc[len(context_enc) :]
            if not cont_enc:
                cont_enc = self.tok.encode(continuation, add_special_tokens=False)
            return context_enc, cont_enc

        def loglikelihood(self, requests) -> List[Tuple[float, bool]]:
            res: List[Tuple[float, bool]] = []
            for req in requests:
                context, continuation = req.args
                ctx_ids, cont_ids = self._encode_pair(context, continuation)
                if not cont_ids:
                    res.append((0.0, True))
                    continue
                inp = (ctx_ids + cont_ids)[-(self._max_length + 1) :]
                inplen = len(inp)
                clen = len(cont_ids)
                x = torch.tensor([inp[:-1]], dtype=torch.long)
                logits = _exl3_forward_logits(self.model, x)[0, inplen - clen - 1 : inplen - 1, :].float().to("cuda")
                lp = F.log_softmax(logits, dim=-1)
                tgt = torch.tensor(cont_ids, dtype=torch.long, device="cuda")
                ll = float(lp.gather(-1, tgt.unsqueeze(-1)).sum().item())
                greedy = bool((lp.argmax(dim=-1) == tgt).all().item())
                res.append((ll, greedy))
            return res

        def loglikelihood_rolling(self, requests):
            raise NotImplementedError()

        def generate_until(self, requests) -> List[str]:
            res: List[str] = []
            for req in requests:
                context, gen_kwargs = req.args
                until = gen_kwargs.get("until", [])
                if isinstance(until, str):
                    until = [until]
                max_gen = int(gen_kwargs.get("max_gen_toks", 256))
                inp_ids = self.tok.encode(context, add_special_tokens=False)
                x = torch.tensor([inp_ids], dtype=torch.long)
                out = _exl3_greedy_generate(
                    self.model, self.cache, x,
                    max_new_tokens=max_gen, eos_ids=self.eos_ids, stop_strings=until, tok=self.tok,
                )
                txt = self.tok.decode(out[0][x.shape[1] :].tolist(), skip_special_tokens=True)
                for st in until:
                    if st and st in txt:
                        txt = txt.split(st, 1)[0]
                res.append(txt)
            return res

    return ExLlamaV3LM


def _run_lmeval(model: Model, tok, cache: Cache, tag: str) -> Tuple[Dict[str, Any], Dict[str, Dict[Any, int]]]:
    import lm_eval

    _patch_chat_template_nothink()
    ExLlamaV3LM = _build_exl3_lmeval_class()
    lm = ExLlamaV3LM(model, tok, cache=cache, max_length=2048)
    t0 = time.time()
    out_mc = lm_eval.simple_evaluate(model=lm, tasks=["arc_easy", "arc_challenge", "piqa", "winogrande"], limit=400, batch_size=1, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
    out_hs = lm_eval.simple_evaluate(model=lm, tasks=["hellaswag"], limit=300, batch_size=1, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
    out_mm = lm_eval.simple_evaluate(model=lm, tasks=["mmlu"], limit=5, batch_size=1, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)
    out_gs = lm_eval.simple_evaluate(model=lm, tasks=["gsm8k"], limit=60, num_fewshot=0, apply_chat_template=True, batch_size=1, gen_kwargs={"max_gen_toks": 256}, random_seed=42, numpy_random_seed=42, torch_random_seed=42, log_samples=True)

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
    del lm
    _free()
    return summary, outcomes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--outcomes-json", required=True)
    ap.add_argument("--cache-dir", default=os.path.join(PROJ_DIR, "cache"))
    ap.add_argument("--ref-gpu-layers", type=int, default=10)
    ap.add_argument("--min-cos", type=float, default=0.96)
    ap.add_argument("--skip-lmeval", action="store_true")
    args = ap.parse_args()

    set_seed(42)
    t_all = time.time()
    sz = _dir_safetensors_bytes(args.model_dir)
    exp_info = {
        "save_dir": args.model_dir,
        "safetensors_bytes": sz,
        "safetensors_gb": round(sz / 1e9, 4),
        "safetensors_gib": round(sz / (1024**3), 4),
        "safetensors_mb": round(sz / (1024**2), 2),
    }
    print(f"=== Upstream EXL3 Eval: {args.tag} | {args.model_dir} | {exp_info['safetensors_gib']:.4f} GiB ({sz:,} B) ===", flush=True)

    config = Config.from_directory(args.model_dir)
    model = Model.from_config(config)
    # EXL3 requires Cache to be created BEFORE model.load() so ShortConv recurrent states allocate on CUDA!
    cache = Cache(model, max_num_tokens=4096)
    model.load(device="cuda:0", progressbar=False)
    bpw_layer, bpw_head, vram_bits = model.get_storage_info()
    fresh_vram_mb = round(torch.cuda.memory_allocated() / (1024**2), 1)
    print(f"[{args.tag}] Loaded | bpw_layer={bpw_layer:.3f} bpw_head={bpw_head:.3f} | fresh_vram={fresh_vram_mb:.1f} MB", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    chunks = torch.load(os.path.join(args.cache_dir, "wikitext2_test_chunks_bos_2048.pt"), weights_only=True)
    sanity = _run_sanity_checks(model, tok, cache, chunks, ref_gpu_layers=args.ref_gpu_layers, min_cos=args.min_cos)
    speed = _bench_exl3_speed(model, cache)
    wt2 = _eval_wt2_exact(model, chunks, args.tag, ref_gpu_layers=args.ref_gpu_layers)
    live = _run_live_suite(model, tok, cache, args.tag)

    lm, oc, paired = {}, {}, {}
    if not args.skip_lmeval:
        lm, oc = _run_lmeval(model, tok, cache, args.tag)
        _save_outcomes(args.outcomes_json, oc)
        for name, fn in [
            ("vs_bf16", "f2_lmeval_outcomes_bf16.json"),
            ("vs_control", "showdown_outcomes_control.json"),
            ("vs_v3", "showdown_outcomes_v3_purekl32.json"),
            ("vs_zd_0st", "showdown_outcomes_cleanroom_zerodrop.json"),
            ("vs_zd_healed", "showdown_outcomes_cleanroom_zerodrop_healed.json"),
        ]:
            p = os.path.join(args.cache_dir, fn)
            if os.path.exists(p):
                paired[name] = _paired_dict(_load_outcomes(p), oc)

    entry = {
        "source": "upstream_exllamav3_v1.7.6",
        "export": exp_info,
        "bpw_layer": round(float(bpw_layer), 4),
        "bpw_head": round(float(bpw_head), 4),
        "fresh_load_vram_mb": fresh_vram_mb,
        "sanity": sanity,
        "speed": speed,
        "wt2_test": wt2,
        "live_suite": live,
        "lmeval": lm,
        "paired_mcnemar": paired,
        "elapsed_sec": round(time.time() - t_all, 1),
    }

    out_all = json.load(open(args.out_json, encoding="utf-8")) if os.path.exists(args.out_json) else {}
    out_all[args.tag] = entry
    save_json(out_all, args.out_json)
    print(f"\n[DONE] Saved {args.tag} -> {args.out_json} in {entry['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
