import inspect
import json
import os
import re
import shutil
import sys
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _find_source_files_dir(model) -> str:
    mod = inspect.getmodule(model.__class__)
    if mod is None or not hasattr(mod, "__file__"):
        raise RuntimeError("Could not locate modeling_lfm3.py source directory.")
    return os.path.dirname(os.path.abspath(mod.__file__))


def _patch_config_py(src: str) -> str:
    anchor = "    use_sandwich_norm: bool = True"
    assert anchor in src, "Anchor not found in configuration_lfm3.py"
    addition = (
        "    use_sandwich_norm: bool = True\n"
        "    intermediate_sizes: list[int] | None = None\n"
        "    mlp_w2_bias: bool = False\n"
        "    bypass_operator_layers: list[int] | None = None"
    )
    return src.replace(anchor, addition, 1)


def _patch_modeling_py(src: str) -> str:
    # 1. Patch Lfm3MLP.__init__ to support per-layer intermediate_sizes and optional w2 bias
    mlp_pat = (
        r"class Lfm3MLP\(nn\.Module\):\s+"
        r"def __init__\(self, config(?::\s*Lfm3Config)?\):\s+"
        r"super\(\)\.__init__\(\)\s+"
        r"(?:self\.\w+\s*=\s*[^\n]+\s+)*?"
        r"self\.w1 = nn\.Linear\(config\.hidden_size, config\.intermediate_size, bias=False\)\s+"
        r"self\.w3 = nn\.Linear\(config\.hidden_size, config\.intermediate_size, bias=False\)\s+"
        r"self\.w2 = nn\.Linear\(config\.intermediate_size, config\.hidden_size, bias=False\)"
    )
    mlp_repl = (
        "class Lfm3MLP(nn.Module):\n"
        "    def __init__(self, config: Lfm3Config, layer_idx: int | None = None):\n"
        "        super().__init__()\n"
        "        sizes = getattr(config, 'intermediate_sizes', None)\n"
        "        inter_dim = sizes[layer_idx] if (sizes is not None and layer_idx is not None) else config.intermediate_size\n"
        "        w2_bias = bool(getattr(config, 'mlp_w2_bias', False))\n"
        "        self.w1 = nn.Linear(config.hidden_size, inter_dim, bias=False)\n"
        "        self.w3 = nn.Linear(config.hidden_size, inter_dim, bias=False)\n"
        "        self.w2 = nn.Linear(inter_dim, config.hidden_size, bias=w2_bias)"
    )
    new_src, n_mlp = re.subn(mlp_pat, mlp_repl, src, count=1)
    assert n_mlp == 1, f"Failed to patch Lfm3MLP (matches={n_mlp})"

    # 2. Patch Lfm3DecoderLayer.__init__ to skip bypassed operator layers & pass layer_idx to Lfm3MLP
    old_dec_init = """        self.is_attention_layer = config.layer_types[layer_idx] in config._attention_layer_types
        self.use_sandwich_norm = config.use_sandwich_norm

        if self.is_attention_layer:
            self.self_attn = Lfm3Attention(config, layer_idx)
        else:
            self.conv = Lfm3ShortConv(config, layer_idx)
        self.feed_forward = Lfm3MLP(config)
        self.operator_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
        if self.use_sandwich_norm:
            self.post_operator_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
            self.post_ffn_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)"""
    new_dec_init = """        self.is_attention_layer = config.layer_types[layer_idx] in config._attention_layer_types
        self.use_sandwich_norm = config.use_sandwich_norm
        bypass_list = getattr(config, "bypass_operator_layers", None) or []
        self.bypass_operator = layer_idx in bypass_list

        if not self.bypass_operator:
            if self.is_attention_layer:
                self.self_attn = Lfm3Attention(config, layer_idx)
            else:
                self.conv = Lfm3ShortConv(config, layer_idx)
            self.operator_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
            if self.use_sandwich_norm:
                self.post_operator_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.feed_forward = Lfm3MLP(config, layer_idx=layer_idx)
        self.ffn_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)
        if self.use_sandwich_norm:
            self.post_ffn_norm = Lfm3RMSNorm(config.hidden_size, eps=config.norm_eps)"""
    assert old_dec_init in new_src, "old_dec_init anchor not found in modeling_lfm3.py"
    new_src = new_src.replace(old_dec_init, new_dec_init, 1)

    # 3. Patch Lfm3DecoderLayer.forward to skip operator cleanly when bypass_operator is True
    old_dec_fwd = """        residual = hidden_states
        if self.is_attention_layer:
            hidden_states, _ = self.self_attn(
                hidden_states=self.operator_norm(hidden_states),
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                **kwargs,
            )
        else:
            hidden_states = self.conv(
                hidden_states=self.operator_norm(hidden_states),
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                seq_idx=seq_idx,
            )
        if self.use_sandwich_norm:
            hidden_states = self.post_operator_norm(hidden_states)
        hidden_states = hidden_states + residual"""
    new_dec_fwd = """        if not getattr(self, "bypass_operator", False):
            residual = hidden_states
            if self.is_attention_layer:
                hidden_states, _ = self.self_attn(
                    hidden_states=self.operator_norm(hidden_states),
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    **kwargs,
                )
            else:
                hidden_states = self.conv(
                    hidden_states=self.operator_norm(hidden_states),
                    past_key_values=past_key_values,
                    attention_mask=attention_mask,
                    seq_idx=seq_idx,
                )
            if self.use_sandwich_norm:
                hidden_states = self.post_operator_norm(hidden_states)
            hidden_states = hidden_states + residual"""
    assert old_dec_fwd in new_src, "old_dec_fwd anchor not found in modeling_lfm3.py"
    new_src = new_src.replace(old_dec_fwd, new_dec_fwd, 1)
    return new_src


def export_compressed_lfm3(
    model,
    tokenizer,
    save_dir: str,
    intermediate_sizes: List[int],
    bypass_operator_layers: List[int],
    mlp_w2_bias: bool = True,
    recipe_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    os.makedirs(save_dir, exist_ok=True)
    src_dir = _find_source_files_dir(model)

    # Copy & patch custom modeling files for standalone HF trust_remote_code reload
    for fn in ("configuration_lfm3.py", "modeling_lfm3.py", "lfm3_conv.py"):
        src_path = os.path.join(src_dir, fn)
        dst_path = os.path.join(save_dir, fn)
        if not os.path.exists(src_path):
            continue
        if fn == "configuration_lfm3.py":
            with open(src_path, "r", encoding="utf-8") as f:
                txt = f.read()
            txt = _patch_config_py(txt)
            with open(dst_path, "w", encoding="utf-8") as f:
                f.write(txt)
        elif fn == "modeling_lfm3.py":
            with open(src_path, "r", encoding="utf-8") as f:
                txt = f.read()
            txt = _patch_modeling_py(txt)
            with open(dst_path, "w", encoding="utf-8") as f:
                f.write(txt)
        else:
            shutil.copy2(src_path, dst_path)

    # Cleanly remove BypassOperator / operator norms from state_dict for exact strict reload
    sd = {}
    bypass_set = set(bypass_operator_layers)
    for k, v in model.state_dict().items():
        skip = False
        for li in bypass_set:
            if (
                f"model.layers.{li}.self_attn." in k
                or f"model.layers.{li}.conv." in k
                or f"model.layers.{li}.operator_norm." in k
                or f"model.layers.{li}.post_operator_norm." in k
            ):
                skip = True
                break
        if not skip:
            sd[k] = v.detach().to(torch.bfloat16) if v.is_floating_point() else v.detach()

    # Update config fields cleanly
    model.config.intermediate_sizes = [int(x) for x in intermediate_sizes]
    model.config.mlp_w2_bias = bool(mlp_w2_bias)
    model.config.bypass_operator_layers = sorted(int(x) for x in bypass_operator_layers)
    model.config.auto_map = {
        "AutoConfig": "configuration_lfm3.Lfm3Config",
        "AutoModel": "modeling_lfm3.Lfm3Model",
        "AutoModelForCausalLM": "modeling_lfm3.Lfm3ForCausalLM",
    }
    model.config.dtype = "bfloat16"
    model.config.save_pretrained(save_dir)

    from safetensors.torch import save_file
    # Drop tied duplicate lm_head.weight if tie_word_embeddings=True
    if getattr(model.config, "tie_word_embeddings", False) and "lm_head.weight" in sd and "model.embed_tokens.weight" in sd:
        sd.pop("lm_head.weight")
    save_file(sd, os.path.join(save_dir, "model.safetensors"), metadata={"format": "pt"})
    tokenizer.save_pretrained(save_dir)

    if recipe_meta is not None:
        with open(os.path.join(save_dir, "compression_recipe.json"), "w", encoding="utf-8") as f:
            json.dump(recipe_meta, f, indent=2)

    size_mb = os.path.getsize(os.path.join(save_dir, "model.safetensors")) / (1024**2)
    print(f"[export] Saved standalone checkpoint to {save_dir} (model.safetensors={size_mb:.1f} MB)", flush=True)
    return {"save_dir": save_dir, "safetensors_mb": round(size_mb, 2)}


def verify_reloaded_checkpoint(save_dir: str, expected_params: Optional[int] = None) -> Dict[str, Any]:
    print(f"[verify-reload] Reloading {save_dir} from scratch via AutoModelForCausalLM...", flush=True)
    tok = AutoTokenizer.from_pretrained(save_dir, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(
        save_dir,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    m.eval()
    seen, total = set(), 0
    for p in m.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += p.numel()

    if expected_params is not None:
        assert total == expected_params, f"Param mismatch: got {total}, expected {expected_params}"

    # 1. Math generation check
    math_msg = [{"role": "user", "content": "Solve for x: 3x + 7 = 28. Give the final integer."}]
    math_txt = tok.apply_chat_template(math_msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp = tok(math_txt, add_special_tokens=False, return_tensors="pt").to("cuda")
    with torch.no_grad():
        logits = m(input_ids=inp["input_ids"], use_cache=False).logits
        finite = bool(torch.isfinite(logits).all().item())
        out = m.generate(**inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
    math_ans = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)

    # 2. Single-needle passkey check
    nk_msg = [{"role": "user", "content": ("The weather was calm and clear. " * 40) + "IMPORTANT: The secret passkey is 739154. " + ("River barges floated slowly past the mill. " * 40) + "\nWhat is the exact 6-digit secret passkey? Reply with only the 6 digits."}]
    nk_txt = tok.apply_chat_template(nk_msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inp_nk = tok(nk_txt, add_special_tokens=False, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out_nk = m.generate(**inp_nk, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
    nk_ans = tok.decode(out_nk[0][inp_nk["input_ids"].shape[1] :], skip_special_tokens=True)

    ok = finite and ("7" in math_ans) and ("739154" in nk_ans)
    res = {
        "ok": ok,
        "total_unique_params": int(total),
        "finite_logits": finite,
        "math_answer": math_ans[:200],
        "niah_answer": nk_ans[:80],
        "niah_pass": "739154" in nk_ans,
    }
    print(f"[verify-reload] ok={ok} params={total:,} niah_pass={res['niah_pass']} math={repr(math_ans[:80])}", flush=True)
    del m
    torch.cuda.empty_cache()
    return res
