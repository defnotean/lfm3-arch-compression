import json
import os
import sys
import time
from typing import Dict, Any

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from common import DEFAULT_MODEL, save_json, set_seed


def find_lfm3_modules():
    conv_mods = []
    model_mods = []
    for name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if "lfm3_conv" in name and hasattr(mod, "can_use_lfm3_conv"):
            conv_mods.append((name, mod))
        if "modeling_lfm3" in name and hasattr(mod, "can_use_lfm3_conv"):
            model_mods.append((name, mod))
    return conv_mods, model_mods


def set_triton_conv_enabled(enabled: bool):
    conv_mods, model_mods = find_lfm3_modules()
    for _n, mod in conv_mods + model_mods:
        if enabled:
            if hasattr(mod, "_orig_can_use_lfm3_conv"):
                mod.can_use_lfm3_conv = mod._orig_can_use_lfm3_conv
        else:
            if not hasattr(mod, "_orig_can_use_lfm3_conv"):
                mod._orig_can_use_lfm3_conv = mod.can_use_lfm3_conv
            mod.can_use_lfm3_conv = lambda *a, **kw: False


def greedy_uncached(model, input_ids: torch.Tensor, max_new_tokens: int = 20):
    cur = input_ids.clone()
    step_logits = []
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(input_ids=cur, use_cache=False)
            lg = out.logits[:, -1, :].float()
            step_logits.append(lg.cpu())
            nxt = lg.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=-1)
    return cur[0, input_ids.shape[1] :].cpu().tolist(), step_logits


def greedy_cached_manual(model, input_ids: torch.Tensor, max_new_tokens: int = 20):
    cache = DynamicCache(config=model.config)
    gen = []
    step_logits = []
    with torch.no_grad():
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
        lg = out.logits[:, -1, :].float()
        step_logits.append(lg.cpu())
        nxt = lg.argmax(dim=-1, keepdim=True)
        gen.append(int(nxt.item()))
        for _ in range(max_new_tokens - 1):
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            lg = out.logits[:, -1, :].float()
            step_logits.append(lg.cpu())
            nxt = lg.argmax(dim=-1, keepdim=True)
            gen.append(int(nxt.item()))
    return gen, step_logits


def compare_logits(ref_list, test_list):
    diffs = []
    kls = []
    for a, b in zip(ref_list, test_list):
        d = (a - b).abs().max().item()
        pa = F.softmax(a, dim=-1)
        lpa = F.log_softmax(a, dim=-1)
        lpb = F.log_softmax(b, dim=-1)
        kl = (pa * (lpa - lpb)).sum(dim=-1).clamp(min=0.0).mean().item()
        diffs.append(round(float(d), 5))
        kls.append(round(float(kl), 5))
    return {"max_abs_diff_per_step": diffs, "kl_per_step": kls, "max_diff_step0": diffs[0], "max_diff_step1": diffs[1] if len(diffs) > 1 else None, "max_diff_step2": diffs[2] if len(diffs) > 2 else None}


def main():
    set_seed(42)
    out_path = "/content/runs/phase1_fixed/00_decode_diagnosis.json"
    diag: Dict[str, Any] = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
    }
    try:
        import triton
        diag["triton"] = triton.__version__
    except Exception:
        diag["triton"] = None

    print(f"[diag] torch={diag['torch']} transformers={diag['transformers']} triton={diag['triton']}", flush=True)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    model.eval()
    conv_mods, model_mods = find_lfm3_modules()
    print(f"[diag] conv_mods={[n for n, _ in conv_mods]} model_mods={[n for n, _ in model_mods]}", flush=True)

    # Test 4: Chat template double-BOS & enable_thinking check
    msgs = [{"role": "user", "content": "Solve for x: 3x + 7 = 28. Answer concisely."}]
    chat_str_default = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids_default_add = tok(chat_str_default, return_tensors="pt")["input_ids"][0].tolist()
    ids_no_add = tok(chat_str_default, add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()
    chat_nothink = None
    try:
        chat_nothink = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception as e:
        chat_nothink = f"ERROR: {e}"
    diag["test4_chat_template"] = {
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "default_str_tail": chat_str_default[-80:],
        "default_str_head": chat_str_default[:60],
        "first_4_ids_add_special_true": ids_default_add[:4],
        "first_4_ids_add_special_false": ids_no_add[:4],
        "double_bos_bug": (len(ids_default_add) > len(ids_no_add) and ids_default_add[0] == tok.bos_token_id),
        "enable_thinking_false_tail": str(chat_nothink)[-100:],
    }
    print(f"[diag] Test 4 double_bos={diag['test4_chat_template']['double_bos_bug']} | head={ids_default_add[:4]} vs {ids_no_add[:4]}", flush=True)
    print(f"[diag] Test 4 enable_thinking=False tail: {repr(diag['test4_chat_template']['enable_thinking_false_tail'])}", flush=True)

    # Test 2: Prefill parity (Triton vs Pure PyTorch F.conv1d) on 512 tokens, B=1 and B=4 left-padded
    print("[diag] Test 2: Prefill parity (Triton vs PyTorch conv)...", flush=True)
    torch.manual_seed(0)
    seq_b1 = torch.randint(1000, 50000, (1, 512), device="cuda", dtype=torch.long)
    seq_b4 = torch.randint(1000, 50000, (4, 512), device="cuda", dtype=torch.long)
    mask_b4 = torch.ones((4, 512), device="cuda", dtype=torch.long)
    mask_b4[1, :50] = 0
    mask_b4[2, :128] = 0
    mask_b4[3, :200] = 0
    seq_b4[mask_b4 == 0] = tok.pad_token_id if tok.pad_token_id is not None else 0

    with torch.no_grad():
        set_triton_conv_enabled(True)
        lg_tr_b1 = model(input_ids=seq_b1, use_cache=False).logits.float()
        lg_tr_b4 = model(input_ids=seq_b4, attention_mask=mask_b4, use_cache=False).logits.float()

        set_triton_conv_enabled(False)
        lg_pt_b1 = model(input_ids=seq_b1, use_cache=False).logits.float()
        lg_pt_b4 = model(input_ids=seq_b4, attention_mask=mask_b4, use_cache=False).logits.float()

    def pair_metrics(a, b, mask=None):
        if mask is not None:
            mb = mask.bool()
            diff = (a - b).abs()[mb].max().item()
            pa = F.softmax(a[mb], dim=-1)
            lpa = F.log_softmax(a[mb], dim=-1)
            lpb = F.log_softmax(b[mb], dim=-1)
        else:
            diff = (a - b).abs().max().item()
            pa = F.softmax(a.reshape(-1, a.shape[-1]), dim=-1)
            lpa = F.log_softmax(a.reshape(-1, a.shape[-1]), dim=-1)
            lpb = F.log_softmax(b.reshape(-1, b.shape[-1]), dim=-1)
        kl = (pa * (lpa - lpb)).sum(dim=-1).clamp(min=0.0).mean().item()
        return {"max_abs_diff": round(float(diff), 5), "mean_kl": round(float(kl), 6)}

    diag["test2_prefill_parity"] = {
        "b1_512": pair_metrics(lg_pt_b1, lg_tr_b1),
        "b4_512_leftpad": pair_metrics(lg_pt_b4, lg_tr_b4, mask=mask_b4),
    }
    print(f"[diag] Test 2 B=1: {diag['test2_prefill_parity']['b1_512']} | B=4 leftpad: {diag['test2_prefill_parity']['b4_512_leftpad']}", flush=True)

    # Test 1 & Test 3 on BOTH math chat prompt (no dup BOS) and plain NIAH prompt
    test_prompts = {
        "math_chat": chat_nothink if isinstance(chat_nothink, str) and not chat_nothink.startswith("ERROR") else chat_str_default,
        "niah_plain": "The secret passkey is 482913. What is the exact 6-digit secret passkey? Reply with only the 6 digits.\nAnswer:",
    }
    diag["tests_1_and_3"] = {}
    for pname, ptxt in test_prompts.items():
        ids = tok(ptxt, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
        # Test 1: Uncached pure PyTorch ref
        set_triton_conv_enabled(False)
        gen_unc_pt, lg_unc_pt = greedy_uncached(model, ids, max_new_tokens=20)
        txt_unc_pt = tok.decode(gen_unc_pt, skip_special_tokens=True)

        # Uncached Triton
        set_triton_conv_enabled(True)
        gen_unc_tr, lg_unc_tr = greedy_uncached(model, ids, max_new_tokens=20)
        txt_unc_tr = tok.decode(gen_unc_tr, skip_special_tokens=True)

        # Test 3a: Cached manual DynamicCache + Triton
        set_triton_conv_enabled(True)
        gen_c_tr, lg_c_tr = greedy_cached_manual(model, ids, max_new_tokens=20)
        txt_c_tr = tok.decode(gen_c_tr, skip_special_tokens=True)

        # Test 3b: Cached manual DynamicCache + Pure PyTorch
        set_triton_conv_enabled(False)
        gen_c_pt, lg_c_pt = greedy_cached_manual(model, ids, max_new_tokens=20)
        txt_c_pt = tok.decode(gen_c_pt, skip_special_tokens=True)

        # Test 3c: model.generate() + Triton
        set_triton_conv_enabled(True)
        with torch.no_grad():
            g_tr = model.generate(input_ids=ids, max_new_tokens=20, do_sample=False, pad_token_id=tok.pad_token_id)
        txt_gen_tr = tok.decode(g_tr[0, ids.shape[1] :], skip_special_tokens=True)

        # Test 3d: model.generate() + Pure PyTorch
        set_triton_conv_enabled(False)
        with torch.no_grad():
            g_pt = model.generate(input_ids=ids, max_new_tokens=20, do_sample=False, pad_token_id=tok.pad_token_id)
        txt_gen_pt = tok.decode(g_pt[0, ids.shape[1] :], skip_special_tokens=True)

        entry = {
            "uncached_pt_text": txt_unc_pt,
            "uncached_triton_text": txt_unc_tr,
            "cached_manual_triton_text": txt_c_tr,
            "cached_manual_pt_text": txt_c_pt,
            "hf_generate_triton_text": txt_gen_tr,
            "hf_generate_pt_text": txt_gen_pt,
            "cmp_uncached_triton_vs_pt": compare_logits(lg_unc_pt[:5], lg_unc_tr[:5]),
            "cmp_cached_triton_vs_uncached_pt": compare_logits(lg_unc_pt[:5], lg_c_tr[:5]),
            "cmp_cached_pt_vs_uncached_pt": compare_logits(lg_unc_pt[:5], lg_c_pt[:5]),
        }
        diag["tests_1_and_3"][pname] = entry
        print(f"\n=== [{pname}] ===", flush=True)
        print(f"  uncached_pt    : {repr(txt_unc_pt)}", flush=True)
        print(f"  uncached_triton: {repr(txt_unc_tr)}", flush=True)
        print(f"  cached_triton  : {repr(txt_c_tr)} | diffs[:5]={entry['cmp_cached_triton_vs_uncached_pt']['max_abs_diff_per_step']}", flush=True)
        print(f"  cached_pt      : {repr(txt_c_pt)} | diffs[:5]={entry['cmp_cached_pt_vs_uncached_pt']['max_abs_diff_per_step']}", flush=True)
        print(f"  hf_gen_triton  : {repr(txt_gen_tr)}", flush=True)
        print(f"  hf_gen_pt      : {repr(txt_gen_pt)}", flush=True)

    # Also test NIAH plain vs chat with enable_thinking=False
    set_triton_conv_enabled(True)
    save_json(diag, out_path)
    print(f"\n[diag] Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
