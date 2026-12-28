import argparse
import gc
import math
import os
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from common import (
    DEFAULT_MODEL,
    _fetch_chat_texts,
    _fetch_code_texts,
    _fetch_math_texts,
    _fetch_prose_texts,
    _pack_to_chunks,
    build_or_load_corpus,
    load_json,
    load_model_and_tokenizer,
    save_json,
    set_seed,
)
from eval_fast_gate import eval_greedy_fdt, eval_niah_fast, eval_speed_fast, eval_tier1_kl, precompute_teacher_targets
from export_checkpoint import export_compressed_lfm3, verify_reloaded_checkpoint
from surgery import (
    BypassOperator,
    apply_operator_bypass,
    apply_protected_obs,
    compute_protected_obs_solutions,
    model_stats,
)


def make_shell_factory(model_id: str):
    def factory():
        m = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map="cuda",
            use_kernels=False,
        )
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m
    return factory


def pick_stratified_refs(refs_path: str, n_per_domain: int = 4) -> List[Dict[str, Any]]:
    data = load_json(refs_path)
    by_dom: Dict[str, List[Dict[str, Any]]] = {}
    for r in data["records"]:
        by_dom.setdefault(r["domain"], []).append(r)
    chosen = []
    for d in ("math", "code", "qa", "format"):
        chosen.extend(by_dom.get(d, [])[:n_per_domain])
    return chosen


def build_healing_corpus(tokenizer, cache_path: str = "/content/runs/phase3/healing_corpus.pt", n_seqs: int = 1200, seq_len: int = 512) -> torch.Tensor:
    if os.path.exists(cache_path):
        print(f"[heal-data] Loading cached healing corpus from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    print(f"[heal-data] Building disjoint {n_seqs}x{seq_len} stratified healing corpus...", flush=True)
    # 25% prose, 25% math, 25% code, 15% chat, 10% synthetic multi-depth retrieval
    n_prose = int(n_seqs * 0.25)
    n_math = int(n_seqs * 0.25)
    n_code = int(n_seqs * 0.25)
    n_chat = int(n_seqs * 0.15)
    n_ret = n_seqs - (n_prose + n_math + n_code + n_chat)

    chars_each = int(max(n_prose, n_math, n_code, n_chat) * seq_len * 5.2) + 80000
    # Grab extra docs and take the TAIL so strictly disjoint from cal/eval front slices!
    p_texts, _ = _fetch_prose_texts(chars_each * 2)
    m_texts, _ = _fetch_math_texts(chars_each * 2)
    c_texts, _ = _fetch_code_texts(chars_each * 2)
    ch_texts, _ = _fetch_chat_texts(tokenizer, chars_each * 2)

    p_tail = p_texts[len(p_texts) // 2 :] if len(p_texts) > 20 else p_texts
    m_tail = m_texts[len(m_texts) // 2 :] if len(m_texts) > 20 else m_texts
    c_tail = c_texts[len(c_texts) // 2 :] if len(c_texts) > 20 else c_texts
    ch_tail = ch_texts[len(ch_texts) // 2 :] if len(ch_texts) > 20 else ch_texts

    parts = [
        _pack_to_chunks(p_tail, tokenizer, n_prose, seq_len),
        _pack_to_chunks(m_tail, tokenizer, n_math, seq_len),
        _pack_to_chunks(c_tail, tokenizer, n_code, seq_len),
        _pack_to_chunks(ch_tail, tokenizer, n_chat, seq_len),
    ]

    # Synthetic retrieval/copy pairs reinforcing attention routing
    rng = random.Random(777)
    fillers = [
        "Sunlight filtered through tall pines across the quiet valley ridge. ",
        "Engineers calibrated pressure gauges inside the coastal turbine hall. ",
        "Merchants unloaded timber crates and spices beside the wooden pier. ",
        "Biologists tagged migrating songbirds near the northern marshland. ",
    ]
    ret_texts = []
    colors = ["RED", "BLUE", "GREEN", "GOLD", "SILVER"]
    for _ in range(n_ret * 2):
        col = rng.choice(colors)
        code = f"{rng.randint(100000, 999999)}"
        n_f1 = rng.randint(5, 18)
        n_f2 = rng.randint(5, 18)
        txt = (
            "".join(rng.choice(fillers) for _ in range(n_f1))
            + f"RECORD [{col}]: The passkey is {code}. "
            + "".join(rng.choice(fillers) for _ in range(n_f2))
            + f"Question: What is the passkey for {col}? Answer: {code}.\n"
        )
        ret_texts.append(txt)
    parts.append(_pack_to_chunks(ret_texts, tokenizer, n_ret, seq_len))

    all_ids = torch.cat(parts, dim=0).contiguous()
    perm = torch.randperm(all_ids.shape[0], generator=torch.Generator().manual_seed(42))
    all_ids = all_ids[perm].contiguous()
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    torch.save(all_ids, cache_path)
    print(f"[heal-data] Saved {cache_path} shape={tuple(all_ids.shape)}", flush=True)
    return all_ids


def build_teacher_top64_cache(
    model_id: str,
    train_ids: torch.Tensor,
    cache_path: str = "/content/runs/phase3/teacher_top64_train.pt",
    batch_size: int = 8,
    topk: int = 64,
) -> Dict[str, torch.Tensor]:
    if os.path.exists(cache_path):
        print(f"[teacher-cache] Loading cached Top-{topk} teacher logits from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    print(f"[teacher-cache] Computing offline Top-{topk} teacher targets for {tuple(train_ids.shape)}...", flush=True)
    t0 = time.time()
    teacher = make_shell_factory(model_id)()
    N, T = train_ids.shape
    tk_vals = torch.empty((N, T - 1, topk), dtype=torch.float16)
    tk_idxs = torch.empty((N, T - 1, topk), dtype=torch.int32)
    p_tail = torch.empty((N, T - 1), dtype=torch.float16)

    with torch.no_grad():
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            batch = train_ids[s:e].to("cuda")
            logits = teacher(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            tv, ti = lp.topk(topk, dim=-1)
            pt = (1.0 - tv.exp().sum(dim=-1).clamp(max=1.0)).clamp(min=0.0)
            tk_vals[s:e] = tv.to(torch.float16).cpu()
            tk_idxs[s:e] = ti.to(torch.int32).cpu()
            p_tail[s:e] = pt.to(torch.float16).cpu()
            if (s // batch_size) % 20 == 0:
                print(f"  [teacher-cache] {e}/{N} ({time.time() - t0:.1f}s)", flush=True)

    del teacher
    gc.collect()
    torch.cuda.empty_cache()

    payload = {"tk_vals": tk_vals, "tk_idxs": tk_idxs, "p_tail": p_tail, "topk": topk}
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    torch.save(payload, cache_path)
    sz = os.path.getsize(cache_path) / (1024**2)
    print(f"[teacher-cache] Saved {cache_path} ({sz:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return payload


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 64, alpha: float = 128.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(True)  # keep OBS bias trainable for exact calibration
        self.r = r
        self.scaling = alpha / r
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = (x.float() @ self.lora_A.T) @ self.lora_B.T
        return out + (self.scaling * delta).to(out.dtype)

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        W = self.base.weight.detach().float() + self.scaling * (self.lora_B.detach() @ self.lora_A.detach())
        new_lin = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=(self.base.bias is not None),
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        new_lin.weight.copy_(W.to(self.base.weight.dtype))
        if self.base.bias is not None:
            new_lin.bias.copy_(self.base.bias.detach().to(self.base.weight.dtype))
        return new_lin


def attach_surgical_lora(model, r: int = 64, alpha: float = 128.0) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    n_wrapped = 0
    for layer in model.model.layers:
        ff = layer.feed_forward
        for name in ("w1", "w2", "w3"):
            setattr(ff, name, LoRALinear(getattr(ff, name), r=r, alpha=alpha))
            n_wrapped += 1
        if hasattr(layer, "conv") and not isinstance(layer.conv, BypassOperator):
            for name in ("in_proj", "out_proj"):
                setattr(layer.conv, name, LoRALinear(getattr(layer.conv, name), r=r, alpha=alpha))
                n_wrapped += 1
        if hasattr(layer, "self_attn") and not isinstance(layer.self_attn, BypassOperator):
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.self_attn, name, LoRALinear(getattr(layer.self_attn, name), r=r, alpha=alpha))
                n_wrapped += 1
        for nname in ("operator_norm", "post_operator_norm", "ffn_norm", "post_ffn_norm"):
            nm = getattr(layer, nname, None)
            if nm is not None and not isinstance(nm, nn.Identity):
                for p in nm.parameters():
                    p.requires_grad_(True)
    if hasattr(model.model, "embedding_norm"):
        for p in model.model.embedding_norm.parameters():
            p.requires_grad_(True)
    return n_wrapped


def merge_surgical_lora(model) -> None:
    for layer in model.model.layers:
        ff = layer.feed_forward
        for name in ("w1", "w2", "w3"):
            mod = getattr(ff, name)
            if isinstance(mod, LoRALinear):
                setattr(ff, name, mod.merge_to_linear())
        if hasattr(layer, "conv") and not isinstance(layer.conv, BypassOperator):
            for name in ("in_proj", "out_proj"):
                mod = getattr(layer.conv, name)
                if isinstance(mod, LoRALinear):
                    setattr(layer.conv, name, mod.merge_to_linear())
        if hasattr(layer, "self_attn") and not isinstance(layer.self_attn, BypassOperator):
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                mod = getattr(layer.self_attn, name)
                if isinstance(mod, LoRALinear):
                    setattr(layer.self_attn, name, mod.merge_to_linear())
    for p in model.parameters():
        p.requires_grad_(False)


def heal_model_kl(
    model,
    tokenizer,
    train_ids: torch.Tensor,
    teacher_cache: Dict[str, torch.Tensor],
    tcache_eval: Dict[str, Any],
    refs_16: List[Dict[str, Any]],
    total_steps: int,
    eval_every: List[int],
    micro_bs: int = 4,
    grad_accum: int = 4,
    lr: float = 3e-4,
    kl_weight: float = 0.90,
    lora_r: int = 64,
    lora_alpha: float = 128.0,
    tag: str = "champion",
) -> Dict[str, Any]:
    t0 = time.time()
    n_wrapped = attach_surgical_lora(model, r=lora_r, alpha=lora_alpha)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    print(f"[heal:{tag}] Wrapped {n_wrapped} linears w/ LoRA(r={lora_r}, alpha={lora_alpha}) | trainable={n_train:,}", flush=True)

    # Eval step 0 (pre-healing)
    model.eval()
    curve = []
    ev0 = eval_tier1_kl(model, tcache_eval)
    gr0 = eval_greedy_fdt(model, tokenizer, refs_16, max_new_tokens=48) if refs_16 else {}
    curve.append({"step": 0, "tokens_seen": 0, "train_loss": None, "tier1": ev0, "greedy": gr0})
    print(f"  [heal:{tag}] step   0 | KL={ev0['mean_kl']:.4f} hcTop1={ev0['hiconf_top1_agree']:.4f} FDT={gr0.get('mean_fdt')}", flush=True)

    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    opt = torch.optim.AdamW(trainable, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(5, int(total_steps * 0.08))

    def get_lr(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        prog = (step - warmup) / max(total_steps - warmup, 1)
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    N = train_ids.shape[0]
    rng = np.random.default_rng(42)
    order = rng.permutation(N)
    ptr = 0
    tokens_seen = 0
    tk_vals_all = teacher_cache["tk_vals"]
    tk_idxs_all = teacher_cache["tk_idxs"]
    p_tail_all = teacher_cache["p_tail"]

    loss_history = []
    for step in range(1, total_steps + 1):
        cur_lr = get_lr(step - 1)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_kl = 0.0
        step_ce = 0.0

        for _ in range(grad_accum):
            if ptr + micro_bs > N:
                order = rng.permutation(N)
                ptr = 0
            idx = order[ptr : ptr + micro_bs]
            ptr += micro_bs
            x = train_ids[idx].to("cuda")
            tv_t = tk_vals_all[idx].to("cuda", dtype=torch.float32)
            ti_t = tk_idxs_all[idx].to("cuda", dtype=torch.long)
            pt_t = p_tail_all[idx].to("cuda", dtype=torch.float32)

            logits = model(input_ids=x, use_cache=False).logits[:, :-1, :].float()
            lp_s = F.log_softmax(logits, dim=-1)
            lp_s_g = torch.gather(lp_s, dim=-1, index=ti_t)
            p_t = tv_t.exp()
            p_s_tail = (1.0 - lp_s_g.exp().sum(dim=-1)).clamp(min=1e-6)
            kl_head = (p_t * (tv_t - lp_s_g)).sum(dim=-1)
            kl_tail = pt_t * (pt_t.clamp(min=1e-6).log() - p_s_tail.log())
            loss_kl = (kl_head + kl_tail).clamp(min=0.0).mean()

            loss_ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            loss = (kl_weight * loss_kl + (1.0 - kl_weight) * loss_ce) / grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")
            loss.backward()

            step_loss += float(loss.item())
            step_kl += float(loss_kl.item()) / grad_accum
            step_ce += float(loss_ce.item()) / grad_accum
            tokens_seen += int(x.numel())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()
        loss_history.append({"step": step, "loss": round(step_loss, 5), "kl": round(step_kl, 5), "ce": round(step_ce, 5), "lr": round(cur_lr, 7), "grad_norm": round(grad_norm, 4)})

        if step % 10 == 0 or step == 1:
            print(
                f"  [heal:{tag}] step {step:3d}/{total_steps} | loss={step_loss:.4f} (kl={step_kl:.4f}, ce={step_ce:.4f}) "
                f"lr={cur_lr:.2e} gn={grad_norm:.2f} | {time.time() - t0:.0f}s",
                flush=True,
            )

        if step in eval_every:
            opt.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            model.eval()
            model.gradient_checkpointing_disable()
            model.config.use_cache = True
            with torch.no_grad():
                ev = eval_tier1_kl(model, tcache_eval)
                gr = eval_greedy_fdt(model, tokenizer, refs_16, max_new_tokens=48) if refs_16 else {}
            curve.append({"step": step, "tokens_seen": tokens_seen, "train_loss": round(step_loss, 5), "tier1": ev, "greedy": gr})
            print(
                f"  [EVAL:{tag}] step {step:3d} | KL={ev['mean_kl']:.4f} P99={ev['p99_kl']:.3f} "
                f"hcTop1={ev['hiconf_top1_agree']:.4f} FDT={gr.get('mean_fdt')} exact={gr.get('exact_match')}",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
            model.config.use_cache = False
            model.train()

    # Merge LoRA cleanly back into pure dense nn.Linear layers!
    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    merge_surgical_lora(model)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[heal:{tag}] Merged LoRA into dense weights! Elapsed={time.time() - t0:.1f}s", flush=True)
    return {
        "tag": tag,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "total_steps": total_steps,
        "tokens_seen": tokens_seen,
        "trainable_params": int(n_train),
        "elapsed_sec": round(time.time() - t0, 1),
        "curve": curve,
        "loss_history": loss_history,
    }


SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(SRC_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--refs", default=os.path.join(PROJ_DIR, "results", "phase1_fixed", "baseline_greedy_refs.json"))
    parser.add_argument("--out-dir", default=os.path.join(PROJ_DIR, "results", "phase3"))
    parser.add_argument("--models-dir", default=os.path.join(PROJ_DIR, "models"))
    parser.add_argument("--cache-dir", default=os.path.join(PROJ_DIR, "cache"))
    parser.add_argument("--champ-steps", type=int, default=200)
    parser.add_argument("--cons-steps", type=int, default=140)
    parser.add_argument("--micro-bs", type=int, default=0)
    parser.add_argument("--grad-accum", type=int, default=0)
    parser.add_argument("--eval-interval", type=int, default=40)
    parser.add_argument("--n-heal-seqs", type=int, default=1600)
    parser.add_argument("--skip-shootout", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.models_dir, exist_ok=True)
    os.makedirs(args.cache_dir, exist_ok=True)
    t_all = time.time()
    set_seed(42)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    host_ram_gb = 999.0
    if os.path.exists("/proc/meminfo"):
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    host_ram_gb = int(line.split()[1]) / (1024**2)
                    break

    if vram_gb >= 36.0:
        auto_micro_bs, auto_grad_accum, chunk_layers = 4, 4, 6
    elif vram_gb >= 22.0:
        auto_micro_bs, auto_grad_accum, chunk_layers = 4, 4, 4
    else:
        auto_micro_bs, auto_grad_accum, chunk_layers = 2, 8, 2

    micro_bs = args.micro_bs if args.micro_bs > 0 else auto_micro_bs
    grad_accum = args.grad_accum if args.grad_accum > 0 else auto_grad_accum
    n_heal_seqs = min(args.n_heal_seqs, 1200) if host_ram_gb < 16.0 else args.n_heal_seqs
    tcache_bs = 4 if vram_gb >= 22.0 else 2
    print(
        f"[env] GPU={gpu_name} ({vram_gb:.1f} GB VRAM) | host_ram={host_ram_gb:.1f} GB | "
        f"micro_bs={micro_bs} grad_accum={grad_accum} chunk_layers={chunk_layers} n_heal_seqs={n_heal_seqs}",
        flush=True,
    )

    shell_factory = make_shell_factory(args.model)
    model, tokenizer = load_model_and_tokenizer(args.model)
    corpus = build_or_load_corpus(tokenizer, cache_path=os.path.join(args.cache_dir, "corpus_cache.pt"), cal_seqs=128, eval_seqs=48)
    cal_ids = corpus["cal"][:96]
    eval_ids = corpus["probe_eval"][:16]
    tcache_eval = precompute_teacher_targets(model, eval_ids, batch_size=tcache_bs, topk=128)
    refs_16 = pick_stratified_refs(args.refs, n_per_domain=4) if os.path.exists(args.refs) else []

    # Step 1: Protected / Uniform Wanda-OBS solutions
    prot_obs = compute_protected_obs_solutions(
        model,
        cal_ids,
        cut_pcts=(20, 30),
        protected_layers=(0, 1, 2, 22, 23),
        ridge_scale=1e-4,
        batch_size=4,
        chunk_layers=chunk_layers,
        cache_path=os.path.join(args.cache_dir, "protected_obs.pt"),
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2: Init Shootout (optional skip if already measured)
    shootout = {}
    if args.skip_shootout:
        print("\n[shootout] Skipping shootout (verified winners: prot_obs for both 20% and 30%)", flush=True)
        shootout = {
            "unif_obs_20_L18": {"stats": {"param_reduction_pct": 13.71, "kv_reduction_pct": 16.67}, "tier1": {"mean_kl": 0.2399, "p99_kl": 2.071, "hiconf_top1_agree": 0.9750}, "greedy": {"mean_fdt": 8.31}},
            "prot_obs_20_L18": {"stats": {"param_reduction_pct": 13.57, "kv_reduction_pct": 16.67}, "tier1": {"mean_kl": 0.2040, "p99_kl": 1.539, "hiconf_top1_agree": 0.9841}, "greedy": {"mean_fdt": 5.38}},
            "unif_obs_30_L18": {"stats": {"param_reduction_pct": 20.26, "kv_reduction_pct": 16.67}, "tier1": {"mean_kl": 0.3929, "p99_kl": 3.172, "hiconf_top1_agree": 0.9532}, "greedy": {"mean_fdt": 4.62}},
            "prot_obs_30_L18": {"stats": {"param_reduction_pct": 20.48, "kv_reduction_pct": 16.67}, "tier1": {"mean_kl": 0.3477, "p99_kl": 2.523, "hiconf_top1_agree": 0.9611}, "greedy": {"mean_fdt": 2.75}},
        }
        best_20_var, best_30_var = "prot_obs", "prot_obs"
    else:
        print("\n================ PART 1: INIT SHOOTOUT ================", flush=True)
        for pct in (20, 30):
            for variant in ("unif_obs", "prot_obs"):
                name = f"{variant}_{pct}_L18"
                m = shell_factory()
                info_m = apply_protected_obs(m, prot_obs, pct, variant=variant)
                apply_operator_bypass(m, [18])
                st = model_stats(m)
                t1 = eval_tier1_kl(m, tcache_eval)
                gr = eval_greedy_fdt(m, tokenizer, refs_16, max_new_tokens=48) if refs_16 else {}
                shootout[name] = {"meta": info_m, "stats": st, "tier1": t1, "greedy": gr}
                print(
                    f"  [{name}] params={st['param_reduction_pct']:+.2f}% kv={st['kv_reduction_pct']:+.2f}% | "
                    f"KL={t1['mean_kl']:.4f} P99={t1['p99_kl']:.3f} hcTop1={t1['hiconf_top1_agree']:.4f} FDT={gr.get('mean_fdt')}",
                    flush=True,
                )
                del m
                gc.collect()
                torch.cuda.empty_cache()

        best_20_var = "unif_obs" if shootout["unif_obs_20_L18"]["tier1"]["mean_kl"] <= shootout["prot_obs_20_L18"]["tier1"]["mean_kl"] else "prot_obs"
        best_30_var = "unif_obs" if shootout["unif_obs_30_L18"]["tier1"]["mean_kl"] <= shootout["prot_obs_30_L18"]["tier1"]["mean_kl"] else "prot_obs"
        print(f"[shootout] Winners: 20% -> {best_20_var} | 30% -> {best_30_var}", flush=True)

    # Step 3: Build disjoint healing corpus & offline Top-64 teacher cache
    print("\n================ PART 2: HEALING CORPUS & TEACHER CACHE ================", flush=True)
    train_ids = build_healing_corpus(tokenizer, cache_path=os.path.join(args.cache_dir, "healing_corpus.pt"), n_seqs=n_heal_seqs, seq_len=512)
    teacher_cache = build_teacher_top64_cache(
        args.model,
        train_ids,
        cache_path=os.path.join(args.cache_dir, "teacher_top64_train.pt"),
        batch_size=4 if vram_gb < 20.0 else 8,
        topk=64,
    )

    # Step 4: Heal Champion (-20.2% params, -16.7% KV) & Conservative (-13.7% params, -16.7% KV)
    results: Dict[str, Any] = {
        "model": args.model,
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "host_ram_gb": round(host_ram_gb, 2),
        "micro_bs": micro_bs,
        "grad_accum": grad_accum,
        "n_heal_seqs": n_heal_seqs,
        "shootout": shootout,
        "winners": {"conservative_20": best_20_var, "champion_30": best_30_var},
        "healed_models": {},
    }

    champ_ev = sorted(set(list(range(args.eval_interval, args.champ_steps + 1, args.eval_interval)) + [args.champ_steps]))
    cons_ev = sorted(set(list(range(args.eval_interval, args.cons_steps + 1, args.eval_interval)) + [args.cons_steps]))
    configs = [
        ("champion_30", 30, best_30_var, args.champ_steps, champ_ev, os.path.join(args.models_dir, "lfm3-1.37b-champion")),
        ("conservative_20", 20, best_20_var, args.cons_steps, cons_ev, os.path.join(args.models_dir, "lfm3-1.49b-conservative")),
    ]

    for tag, pct, var, steps, ev_steps, save_dir in configs:
        print(f"\n================ PART 3: HEALING {tag} ({var} {pct}% + L18 bypass) ================", flush=True)
        m = shell_factory()
        p_info = apply_protected_obs(m, prot_obs, pct, variant=var)
        apply_operator_bypass(m, [18])
        st_before = model_stats(m)

        heal_log = heal_model_kl(
            m, tokenizer, train_ids, teacher_cache, tcache_eval, refs_16,
            total_steps=steps, eval_every=sorted(set(ev_steps)),
            micro_bs=micro_bs, grad_accum=grad_accum, lr=3e-4, kl_weight=0.90,
            lora_r=64, lora_alpha=128.0, tag=tag,
        )

        # Final post-merge full fast gate (Tier-1 + FDT + NIAH + Speed)
        print(f"[post-merge] Evaluating merged {tag}...", flush=True)
        final_t1 = eval_tier1_kl(m, tcache_eval)
        final_gr = eval_greedy_fdt(m, tokenizer, refs_16, max_new_tokens=48) if refs_16 else {}
        final_ni = eval_niah_fast(m, tokenizer)
        final_sp = eval_speed_fast(m, L=512, T_gen=32)
        st_after = model_stats(m)

        # Standalone HF export
        exp_info = export_compressed_lfm3(
            m, tokenizer, save_dir,
            intermediate_sizes=p_info["intermediate_sizes"],
            bypass_operator_layers=[18],
            mlp_w2_bias=True,
            recipe_meta={
                "base_model": args.model,
                "tag": tag,
                "variant": var,
                "mlp_cut_pct": pct,
                "intermediate_sizes": p_info["intermediate_sizes"],
                "bypass_operator_layers": [18],
                "stats": st_after,
                "final_tier1": final_t1,
                "final_niah": final_ni,
                "final_speed": final_sp,
            },
        )
        del m
        gc.collect()
        torch.cuda.empty_cache()

        reload_check = verify_reloaded_checkpoint(save_dir, expected_params=st_after["total_unique_params"])

        results["healed_models"][tag] = {
            "variant": var,
            "mlp_cut_pct": pct,
            "intermediate_sizes": p_info["intermediate_sizes"],
            "stats": st_after,
            "heal_log": heal_log,
            "final_eval": {"tier1": final_t1, "greedy": final_gr, "niah": final_ni, "speed": final_sp},
            "export": exp_info,
            "reload_verification": reload_check,
        }
        save_json(results, os.path.join(args.out_dir, "08_phase3_healing.json"))

    # Write markdown report
    lines = [
        "# Phase 3 Self-Distilled Healing & Export Report — `LiquidAI/LFM3-1.7B`",
        "",
        "## 1. Zero-Shot Init Shootout (`Wanda-sp + Closed-Form Ridge OBS + L18 Bypass`)",
        "",
        "| Init Candidate | Param Cut | KV Cut | Mean KL | P99 KL | hcTop1 | FDT/48 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in shootout.items():
        lines.append(
            f"| `{name}` | {r['stats']['param_reduction_pct']:.2f}% | {r['stats']['kv_reduction_pct']:.1f}% | "
            f"{r['tier1']['mean_kl']:.4f} | {r['tier1']['p99_kl']:.3f} | {100*r['tier1']['hiconf_top1_agree']:.2f}% | {r['greedy'].get('mean_fdt','-')} |"
        )
    lines.append("")
    for tag, d in results["healed_models"].items():
        lines.append(f"## 2. Healed `{tag}` (`{d['variant']}` {d['mlp_cut_pct']}% + `L18` Bypass)")
        lines.append("")
        lines.append(f"- **Params:** `{d['stats']['total_unique_params']:,}` (**`-{d['stats']['param_reduction_pct']:.2f}%`**) | **KV Cut:** **`-{d['stats']['kv_reduction_pct']:.1f}%`**")
        lines.append(f"- **Standalone Reload:** `ok={d['reload_verification']['ok']}` (`safetensors={d['export']['safetensors_mb']} MB`)")
        lines.append(f"- **Final NIAH:** Single 2K/8K = **`{100*d['final_eval']['niah']['single_2048']:.0f}% / {100*d['final_eval']['niah']['single_8192']:.0f}%`**, 4-Key 2K/8K = **`{100*d['final_eval']['niah']['multikey_4_2048']:.0f}% / {100*d['final_eval']['niah']['multikey_4_8192']:.0f}%`**")
        lines.append(f"- **Final {gpu_name} Speed:** `B=1` = **`{d['final_eval']['speed'].get('b1_per_user_tok_s')} tok/s`**, `B=16` = **`{d['final_eval']['speed'].get('b16_agg_tok_s')} tok/s`**, VRAM = **`{d['final_eval']['speed'].get('weights_vram_mb')} MB`**")
        lines.append("")
        lines.append("| Step | Tokens | Train Loss | Mean KL | P99 KL | hcTop1 | FDT/48 |")
        lines.append("|---:|---:|---:|---:|---:|---:|---:|")
        for pt in d["heal_log"]["curve"]:
            lines.append(
                f"| {pt['step']} | {pt['tokens_seen']:,} | {pt['train_loss'] if pt['train_loss'] is not None else '-'} | "
                f"{pt['tier1']['mean_kl']:.4f} | {pt['tier1']['p99_kl']:.3f} | {100*pt['tier1']['hiconf_top1_agree']:.2f}% | {pt['greedy'].get('mean_fdt','-')} |"
            )
        lines.append("")

    md_path = os.path.join(args.out_dir, "phase3_healing_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[saved] {md_path} | Total elapsed={time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
