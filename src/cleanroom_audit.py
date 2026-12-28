"""Automated Cryptographic Clean-Room Contamination Auditor.

Verifies zero leakage between calibration/healing token tensors and all evaluation benchmarks:
  - SHA-256 digests of raw cal_ids and heal_ids tensors
  - Prohibited keyword/template scan (passkey, vault passkey, incident log, gsm8k '####')
  - Exact 12-token n-gram overlap against WikiText-2 raw test chunks
  - Exact 12-word (normalized lowercase) n-gram overlap against GSM8K test questions
"""
import hashlib
import re
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import torch

PROHIBITED_KEYWORDS: Tuple[str, ...] = (
    "secret verification passkey",
    "vault passkey",
    "on-call sre",
    "inc-",
)
GSM8K_DELIM_RE = re.compile(r"####\s*-?\d")


def _tensor_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(arr).hexdigest()


def _normalize_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _token_ngrams(seq: List[int], n: int = 12) -> Set[Tuple[int, ...]]:
    if len(seq) < n:
        return set()
    return {tuple(seq[i : i + n]) for i in range(len(seq) - n + 1)}


def _word_ngrams(words: List[str], n: int = 12) -> Set[Tuple[str, ...]]:
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def _load_gsm8k_test_questions() -> List[str]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    return [str(r["question"]) for r in ds]


def run_cleanroom_audit(
    cal_ids: torch.Tensor,
    heal_ids: torch.Tensor,
    tokenizer,
    wt2_test_chunks: torch.Tensor,
    gsm8k_test_texts: Optional[Iterable[str]] = None,
    ngram_n: int = 12,
    extra_keywords: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Run full clean-room contamination audit and return structured certificate dict."""
    keywords = [k.lower() for k in (tuple(PROHIBITED_KEYWORDS) + tuple(extra_keywords or ()))]

    if gsm8k_test_texts is None:
        gsm8k_list = _load_gsm8k_test_questions()
    else:
        gsm8k_list = [str(x) for x in gsm8k_test_texts]

    # Build reference 12-token n-gram set for WikiText-2 raw test
    wt2_set: Set[Tuple[int, ...]] = set()
    wt2_cpu = wt2_test_chunks.detach().cpu().tolist()
    for row in wt2_cpu:
        wt2_set.update(_token_ngrams(row, n=ngram_n))

    # Build reference 12-word n-gram set for GSM8K test questions
    gsm_set: Set[Tuple[str, ...]] = set()
    for q in gsm8k_list:
        gsm_set.update(_word_ngrams(_normalize_words(q), n=ngram_n))

    keyword_hits: Dict[str, int] = {k: 0 for k in keywords}
    keyword_hits["gsm8k_delim_####_num"] = 0
    keyword_samples: List[Dict[str, str]] = []
    wt2_hits = 0
    gsm_hits = 0
    wt2_sample_seqs: List[str] = []
    gsm_sample_seqs: List[str] = []

    def _scan_split(split_name: str, tensor: torch.Tensor) -> None:
        nonlocal wt2_hits, gsm_hits
        rows = tensor.detach().cpu().tolist()
        for idx, tok_row in enumerate(rows):
            # 1. Exact token n-gram vs WikiText-2 raw test
            if len(tok_row) >= ngram_n:
                for i in range(len(tok_row) - ngram_n + 1):
                    if tuple(tok_row[i : i + ngram_n]) in wt2_set:
                        wt2_hits += 1
                        if len(wt2_sample_seqs) < 5:
                            wt2_sample_seqs.append(f"{split_name}[{idx}]@tok{i}")
                        break

            txt = tokenizer.decode(tok_row, skip_special_tokens=False)
            txt_lo = txt.lower()

            # 2. Prohibited keyword/template scan (+ exact GSM8K '#### <num>' delimiter regex to avoid Python '#####' banners)
            for kw in keywords:
                if kw in txt_lo:
                    keyword_hits[kw] += 1
                    if len(keyword_samples) < 10:
                        pos = txt_lo.find(kw)
                        snip = txt[max(0, pos - 30) : pos + len(kw) + 40].replace("\n", " ")
                        keyword_samples.append({"split": split_name, "idx": str(idx), "keyword": kw, "snippet": snip})
            m_gsm = GSM8K_DELIM_RE.search(txt)
            if m_gsm:
                keyword_hits["gsm8k_delim_####_num"] += 1
                if len(keyword_samples) < 10:
                    pos = m_gsm.start()
                    snip = txt[max(0, pos - 30) : pos + 40].replace("\n", " ")
                    keyword_samples.append({"split": split_name, "idx": str(idx), "keyword": "gsm8k_delim_####_num", "snippet": snip})

            # 3. Exact word n-gram vs GSM8K test questions
            words = _normalize_words(txt)
            if len(words) >= ngram_n:
                for i in range(len(words) - ngram_n + 1):
                    if tuple(words[i : i + ngram_n]) in gsm_set:
                        gsm_hits += 1
                        if len(gsm_sample_seqs) < 5:
                            gsm_sample_seqs.append(f"{split_name}[{idx}]@w{i}")
                        break

    _scan_split("cal", cal_ids)
    _scan_split("heal", heal_ids)

    total_kw = sum(keyword_hits.values())
    passed = (total_kw == 0) and (wt2_hits == 0) and (gsm_hits == 0)

    return {
        "passed": passed,
        "ngram_n": ngram_n,
        "n_cal_seqs": int(cal_ids.shape[0]),
        "n_heal_seqs": int(heal_ids.shape[0]),
        "n_wt2_ref_chunks": int(wt2_test_chunks.shape[0]),
        "n_gsm8k_ref_questions": len(gsm8k_list),
        "sha256": {
            "cal_ids": _tensor_sha256(cal_ids),
            "heal_ids": _tensor_sha256(heal_ids),
        },
        "keyword_hits_total": total_kw,
        "keyword_hits": keyword_hits,
        "keyword_samples": keyword_samples,
        "wt2_12gram_overlaps": wt2_hits,
        "wt2_overlap_samples": wt2_sample_seqs,
        "gsm8k_12gram_overlaps": gsm_hits,
        "gsm8k_overlap_samples": gsm_sample_seqs,
    }
