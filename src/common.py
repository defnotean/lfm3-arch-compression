import json
import os
import platform
import random
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "LiquidAI/LFM3-1.7B"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _to_serializable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(x) for x in obj]
    if isinstance(obj, (np.floating, np.integer)):
        val = obj.item()
        if isinstance(val, float) and (np.isnan(val) or np.isinf(val)):
            return None
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _to_serializable(obj.tolist())
    if isinstance(obj, torch.Tensor):
        return _to_serializable(obj.detach().cpu().tolist())
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_to_serializable(obj), f, indent=2)
    print(f"[saved] {path}", flush=True)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_and_tokenizer(model_id: str = DEFAULT_MODEL, device: str = "cuda"):
    t0 = time.time()
    print(f"[load] Loading tokenizer for {model_id}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    print(f"[load] Loading model {model_id} in bf16 on {device}...", flush=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map=device,
            use_kernels=False,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map=device,
        )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[load] Loaded in {time.time() - t0:.1f}s | layers={model.config.num_hidden_layers}", flush=True)
    return model, tokenizer


def count_parameters_breakdown(model) -> Dict[str, Any]:
    counts = {
        "embed_tokens": 0,
        "conv": 0,
        "full_attention": 0,
        "sliding_attention": 0,
        "feed_forward": 0,
        "norms": 0,
        "other": 0,
    }
    layer_types = getattr(model.config, "layer_types", [])
    seen_ptrs = set()
    total_unique = 0

    for name, p in model.named_parameters():
        ptr = p.data_ptr()
        n = p.numel()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        total_unique += n

        if "embed_tokens" in name or "lm_head" in name:
            counts["embed_tokens"] += n
        elif "feed_forward" in name:
            counts["feed_forward"] += n
        elif ".conv." in name:
            if "norm" in name:
                counts["norms"] += n
            else:
                counts["conv"] += n
        elif ".self_attn." in name:
            if "q_norm" in name or "k_norm" in name or "layernorm" in name:
                counts["norms"] += n
            else:
                # Determine layer idx
                parts = name.split(".")
                lidx = None
                for i, part in enumerate(parts):
                    if part == "layers" and i + 1 < len(parts):
                        try:
                            lidx = int(parts[i + 1])
                        except ValueError:
                            pass
                        break
                lt = layer_types[lidx] if lidx is not None and lidx < len(layer_types) else "full_attention"
                if lt == "sliding_attention":
                    counts["sliding_attention"] += n
                else:
                    counts["full_attention"] += n
        elif "norm" in name:
            counts["norms"] += n
        else:
            counts["other"] += n

    pcts = {k: round(100.0 * v / max(total_unique, 1), 4) for k, v in counts.items()}
    return {
        "counts": counts,
        "percentages": pcts,
        "total_unique": total_unique,
        "layer_types": list(layer_types),
        "tied_embeddings": bool(getattr(model.config, "tie_word_embeddings", False)),
    }


def get_env_fingerprint(model=None) -> Dict[str, Any]:
    import transformers

    triton_ver = None
    try:
        import triton
        triton_ver = triton.__version__
    except Exception:
        pass

    gpu_info = {}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_info = {
            "name": props.name,
            "vram_gb": round(props.total_memory / (1024**3), 2),
            "sm_count": props.multi_processor_count,
            "compute_capability": f"{props.major}.{props.minor}",
            "cuda_version": torch.version.cuda,
        }

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "triton": triton_ver,
        "gpu": gpu_info,
    }
    if model is not None:
        info["params"] = count_parameters_breakdown(model)
        cfg = model.config
        info["config_summary"] = {
            "model_type": getattr(cfg, "model_type", None),
            "hidden_size": getattr(cfg, "hidden_size", None),
            "intermediate_size": getattr(cfg, "intermediate_size", None),
            "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
            "num_attention_heads": getattr(cfg, "num_attention_heads", None),
            "num_key_value_heads": getattr(cfg, "num_key_value_heads", None),
            "head_dim": getattr(cfg, "head_dim", None),
            "vocab_size": getattr(cfg, "vocab_size", None),
            "conv_L_cache": getattr(cfg, "conv_L_cache", None),
            "sliding_window": getattr(cfg, "sliding_window", None),
            "use_sandwich_norm": getattr(cfg, "use_sandwich_norm", None),
            "max_position_embeddings": getattr(cfg, "max_position_embeddings", None),
            "rope_parameters": getattr(cfg, "rope_parameters", None),
        }
    return info


def _fetch_prose_texts(needed_chars: int) -> Tuple[List[str], str]:
    from datasets import load_dataset
    try:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        texts, total = [], 0
        for row in ds:
            t = (row.get("text") or "").strip()
            if len(t) > 100:
                texts.append(t)
                total += len(t)
            if total >= needed_chars:
                break
        if total >= needed_chars // 2:
            return texts, "HuggingFaceFW/fineweb-edu:sample-10BT"
    except Exception as e:
        print(f"[corpus] fineweb-edu fallback ({e})", flush=True)

    try:
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
        texts, total = [], 0
        for row in ds:
            t = (row.get("text") or "").strip()
            if len(t) > 100:
                texts.append(t)
                total += len(t)
            if total >= needed_chars:
                break
        if total >= needed_chars // 4:
            return texts, "Salesforce/wikitext:wikitext-103-raw-v1"
    except Exception as e:
        print(f"[corpus] wikitext fallback ({e})", flush=True)

    base = (
        "Modern language models combine architectural efficiency with large-scale pretraining to solve "
        "reasoning, coding, scientific, and conversational tasks. Hybrid models interleave gated short "
        "convolutions with sparse global attention to drastically shrink memory footprints while keeping "
        "long-context associative recall intact. "
    )
    return [base] * max(1, (needed_chars // len(base)) + 1), "synthetic_prose"


def _fetch_math_texts(needed_chars: int) -> Tuple[List[str], str]:
    from datasets import load_dataset
    try:
        ds = load_dataset("openai/gsm8k", "main", split="train")
        texts, total = [], 0
        for row in ds:
            t = f"Problem: {row['question']}\nSolution: {row['answer']}\n"
            texts.append(t)
            total += len(t)
            if total >= needed_chars:
                break
        return texts, "openai/gsm8k:main/train"
    except Exception as e:
        print(f"[corpus] gsm8k fallback ({e})", flush=True)

    try:
        ds = load_dataset("TIGER-Lab/MathInstruct", split="train", streaming=True)
        texts, total = [], 0
        for row in ds:
            t = f"Problem: {row.get('instruction', '')}\nSolution: {row.get('output', '')}\n"
            texts.append(t)
            total += len(t)
            if total >= needed_chars:
                break
        return texts, "TIGER-Lab/MathInstruct:train"
    except Exception as e:
        print(f"[corpus] MathInstruct fallback ({e})", flush=True)

    texts = []
    rng = random.Random(123)
    while sum(len(x) for x in texts) < needed_chars:
        a, b, c = rng.randint(10, 999), rng.randint(2, 50), rng.randint(1, 200)
        texts.append(f"Problem: Compute ({a} * {b}) + {c}.\nSolution: {a} * {b} = {a*b}. Adding {c} gives {a*b+c}. #### {a*b+c}\n")
    return texts, "synthetic_math"


def _fetch_code_texts(needed_chars: int) -> Tuple[List[str], str]:
    from datasets import load_dataset
    for repo, split, fmt in [
        ("iamtarun/python_code_instructions_18k_alpaca", "train", lambda r: f"# {r.get('instruction','')}\n{r.get('output','')}\n"),
        ("flytech/python-codes-25k", "train", lambda r: f"# {r.get('instruction','')}\n{r.get('output','')}\n"),
    ]:
        try:
            ds = load_dataset(repo, split=split, streaming=True)
            texts, total = [], 0
            for row in ds:
                t = fmt(row).strip()
                if len(t) > 60:
                    texts.append(t + "\n")
                    total += len(t)
                if total >= needed_chars:
                    break
            if total >= needed_chars // 3:
                return texts, f"{repo}:{split}"
        except Exception as e:
            print(f"[corpus] {repo} fallback ({e})", flush=True)

    base = (
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target:\n"
        "            return mid\n"
        "        if arr[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1\n\n"
    )
    return [base] * max(1, (needed_chars // len(base)) + 1), "synthetic_code"


def _fetch_chat_texts(tokenizer, needed_chars: int) -> Tuple[List[str], str]:
    from datasets import load_dataset
    try:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        texts, total = [], 0
        for row in ds:
            msgs = row.get("messages") or []
            if not msgs:
                continue
            try:
                t = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                t = "\n".join(f"{m.get('role','user')}: {m.get('content','')}" for m in msgs)
            if len(t) > 80:
                texts.append(t)
                total += len(t)
            if total >= needed_chars:
                break
        if total >= needed_chars // 3:
            return texts, "HuggingFaceH4/ultrachat_200k:train_sft"
    except Exception as e:
        print(f"[corpus] ultrachat fallback ({e})", flush=True)

    try:
        ds = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
        texts, total = [], 0
        for row in ds:
            user = f"{row.get('instruction','')}\n{row.get('input','')}".strip()
            asst = (row.get("output") or "").strip()
            if not user or not asst:
                continue
            msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": asst}]
            try:
                t = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            except Exception:
                t = f"User: {user}\nAssistant: {asst}\n"
            texts.append(t)
            total += len(t)
            if total >= needed_chars:
                break
        if total >= needed_chars // 3:
            return texts, "tatsu-lab/alpaca:train"
    except Exception as e:
        print(f"[corpus] alpaca fallback ({e})", flush=True)

    base = "User: Explain attention vs convolution simply.\nAssistant: Convolution mixes nearby tokens with a fixed window; attention lets every token read from any earlier token.\n"
    return [base] * max(1, (needed_chars // len(base)) + 1), "synthetic_chat"


def _pack_to_chunks(texts: List[str], tokenizer, num_chunks: int, seq_len: int) -> torch.Tensor:
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    bos_id = tokenizer.bos_token_id
    all_ids: List[int] = []
    target = num_chunks * seq_len + seq_len
    for t in texts:
        ids = tokenizer.encode(t, add_special_tokens=False)
        if not ids:
            continue
        if bos_id is not None:
            all_ids.append(bos_id)
        all_ids.extend(ids)
        all_ids.append(eos_id)
        if len(all_ids) >= target:
            break
    if len(all_ids) < num_chunks * seq_len:
        # Repeat deterministically if a source was short
        reps = (num_chunks * seq_len // max(len(all_ids), 1)) + 1
        all_ids = (all_ids * reps)
    arr = torch.tensor(all_ids[: num_chunks * seq_len], dtype=torch.long)
    return arr.view(num_chunks, seq_len)


def build_or_load_corpus(
    tokenizer,
    cache_path: str = "/content/runs/phase1/corpus_cache.pt",
    cal_seqs: int = 128,
    eval_seqs: int = 48,
    seq_len: int = 1024,
    seed: int = 42,
) -> Dict[str, Any]:
    if os.path.exists(cache_path):
        print(f"[corpus] Loading cached corpus from {cache_path}", flush=True)
        return torch.load(cache_path, weights_only=False)

    set_seed(seed)
    assert cal_seqs % 4 == 0 and eval_seqs % 4 == 0, "cal_seqs and eval_seqs must be divisible by 4"
    cal_per = cal_seqs // 4
    eval_per = eval_seqs // 4
    total_per = cal_per + eval_per
    needed_chars = int(total_per * seq_len * 5.2) + 20000

    print(f"[corpus] Building stratified corpus: cal={cal_seqs}x{seq_len}, eval={eval_seqs}x{seq_len}...", flush=True)
    domains = [
        ("prose", *_fetch_prose_texts(needed_chars)),
        ("math", *_fetch_math_texts(needed_chars)),
        ("code", *_fetch_code_texts(needed_chars)),
        ("chat", *_fetch_chat_texts(tokenizer, needed_chars)),
    ]

    cal_parts, eval_parts = [], []
    cal_domains, eval_domains = [], []
    meta = {"cal_seqs": cal_seqs, "eval_seqs": eval_seqs, "seq_len": seq_len, "seed": seed, "sources": {}}

    for name, texts, src in domains:
        chunks = _pack_to_chunks(texts, tokenizer, total_per, seq_len)
        cal_parts.append(chunks[:cal_per])
        eval_parts.append(chunks[cal_per:total_per])
        cal_domains.extend([name] * cal_per)
        eval_domains.extend([name] * eval_per)
        meta["sources"][name] = {
            "source": src,
            "cal_tokens": int(cal_per * seq_len),
            "eval_tokens": int(eval_per * seq_len),
        }
        print(f"  - {name}: {src} | cal={cal_per} seqs, eval={eval_per} seqs", flush=True)

    payload = {
        "cal": torch.cat(cal_parts, dim=0).contiguous(),
        "probe_eval": torch.cat(eval_parts, dim=0).contiguous(),
        "cal_domains": cal_domains,
        "eval_domains": eval_domains,
        "meta": meta,
    }
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    torch.save(payload, cache_path)
    save_json(meta, os.path.join(os.path.dirname(cache_path), "corpus_meta.json"))
    return payload
