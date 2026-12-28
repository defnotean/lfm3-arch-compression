import argparse
import glob
import json
import os
import random
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np
import torch

from common import DEFAULT_MODEL, load_model_and_tokenizer, save_json, set_seed

HAYSTACK_PARAGRAPHS = [
    "The morning mist drifted slowly across the stone bridge while bakers opened shutters along the quiet street. Lanterns dimmed as sunlight touched the slate rooftops and river barges slid past the old mill.",
    "Astronomers catalogued faint variable stars in the southern hemisphere, comparing archival glass plates with digital frames captured months apart to measure subtle shifts in brightness and orbital periods.",
    "Botanists working in coastal wetlands recorded how salt-tolerant grasses trap fine sediment during high tides, gradually stabilizing shifting mudflats and sheltering juvenile fish from open water currents.",
    "Clockmakers calibrated heavy brass pendulums in a temperature-controlled cellar, noting tiny variations caused by humidity changes inside the oak cases and adjusting counterweights by fractions of a gram.",
    "Geologists traced layered basalt cliffs along the canyon rim, mapping ancient volcanic flows and collecting samples to estimate cooling rates and magnetic field orientations from millions of years ago.",
    "Librarians reorganized decades of maritime journals, indexing weather logs, harbor soundings, and cargo manifests so historians could reconstruct forgotten trade routes between distant island ports.",
    "Acoustic engineers tested curved timber panels inside the renovated concert hall, measuring echo decay across balconies and tuning felt absorbers to keep lower frequencies warm without muddying clarity.",
    "Agronomists rotated drought-resistant legumes through sandy test plots, tracking soil nitrogen levels and root depth after seasonal rains to compare yields against traditional continuous grain cultivation.",
]


def build_haystack_text(tokenizer, target_tokens: int, needle: str, depth: float, seed: int) -> str:
    rng = random.Random(seed)
    paras = []
    # Estimate ~38 tokens per paragraph; overbuild slightly then trim cleanly
    est_paras = max(4, int(target_tokens / 32) + 6)
    for _ in range(est_paras):
        paras.append(rng.choice(HAYSTACK_PARAGRAPHS))
    full_ids = tokenizer.encode("\n\n".join(paras), add_special_tokens=False)
    needle_ids = tokenizer.encode(f"\n\n{needle}\n\n", add_special_tokens=False)
    keep_len = max(128, target_tokens - len(needle_ids) - 64)
    full_ids = full_ids[:keep_len]
    ins_pos = int(len(full_ids) * depth)
    combined = full_ids[:ins_pos] + needle_ids + full_ids[ins_pos:]
    return tokenizer.decode(combined, skip_special_tokens=True)


def run_niah_suite(model, tokenizer, lengths: List[int], depths: List[float], trials: int = 4) -> Dict[str, Any]:
    results = {"single": {}, "multikey_4": {}}
    colors = ["CRIMSON", "COBALT", "EMERALD", "AMBER"]

    for mode in ("single", "multikey_4"):
        total_ok, total_n = 0, 0
        for L in lengths:
            by_depth = {}
            l_ok, l_n = 0, 0
            for d in depths:
                hits = 0
                for t in range(trials):
                    seed = 1000 * L + int(d * 100) + t + (50000 if mode == "multikey_4" else 0)
                    rng = random.Random(seed)
                    if mode == "single":
                        code = f"{rng.randint(100000, 999999)}"
                        needle = f"IMPORTANT NOTE: The secret verification passkey is {code}. Remember this exact number."
                        hay = build_haystack_text(tokenizer, L, needle, d, seed)
                        user_msg = f"{hay}\n\nQuestion: What is the exact 6-digit secret verification passkey mentioned in the text above? Reply with only the 6 digits."
                        target = code
                    else:
                        codes = {c: f"{rng.randint(100000, 999999)}" for c in colors}
                        target_color = rng.choice(colors)
                        target = codes[target_color]
                        # Spread 4 needles around depth d (jittered)
                        base_paras = [rng.choice(HAYSTACK_PARAGRAPHS) for _ in range(max(12, int(L / 32) + 8))]
                        full_ids = tokenizer.encode("\n\n".join(base_paras), add_special_tokens=False)
                        needles = [
                            tokenizer.encode(f"\n\nRECORD [{c}]: The vault passkey for {c} is {codes[c]}.\n\n", add_special_tokens=False)
                            for c in colors
                        ]
                        keep_len = max(200, L - sum(len(x) for x in needles) - 80)
                        full_ids = full_ids[:keep_len]
                        positions = sorted(
                            [max(0, min(keep_len, int(keep_len * np.clip(d + off, 0.03, 0.97)))) for off in (-0.18, -0.06, 0.06, 0.18)]
                        )
                        rng.shuffle(needles)
                        chunks = []
                        prev = 0
                        for pos, nids in zip(positions, needles):
                            chunks.extend(full_ids[prev:pos])
                            chunks.extend(nids)
                            prev = pos
                        chunks.extend(full_ids[prev:])
                        hay = tokenizer.decode(chunks, skip_special_tokens=True)
                        user_msg = f"{hay}\n\nQuestion: What is the exact 6-digit vault passkey for {target_color}? Reply with only the 6 digits."

                    try:
                        prompt = tokenizer.apply_chat_template(
                            [{"role": "user", "content": user_msg}],
                            tokenize=False,
                            add_generation_prompt=True,
                            enable_thinking=False,
                        )
                    except Exception:
                        prompt = user_msg + "\nAnswer:"
                    inp = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
                    with torch.no_grad():
                        out = model.generate(
                            **inp,
                            max_new_tokens=48,
                            do_sample=False,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                    gen = tokenizer.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
                    if target in gen:
                        hits += 1
                by_depth[f"{d:.2f}"] = round(hits / trials, 3)
                l_ok += hits
                l_n += trials
            total_ok += l_ok
            total_n += l_n
            results[mode][str(L)] = {
                "acc": round(l_ok / max(l_n, 1), 4),
                "by_depth": by_depth,
            }
            print(f"  [NIAH {mode}] L={L:5d} | acc={l_ok}/{l_n} ({100*l_ok/max(l_n,1):.1f}%) | depths={by_depth}", flush=True)
        results[f"{mode}_overall"] = round(total_ok / max(total_n, 1), 4)
    return results


def build_100_prompts() -> List[Dict[str, str]]:
    prompts = []
    # 25 math
    math_qs = [
        "Solve for x: 3x + 7 = 28. Show concise steps and give the final integer.",
        "A store sells apples for $2 each and oranges for $3 each. If Maria buys 5 apples and 4 oranges and pays with $50, how much change does she get?",
        "What is 17 * 23? Show work.",
        "If a train travels 180 km in 2.5 hours, what is its average speed in km/h?",
        "A rectangle has perimeter 42 cm and length 13 cm. What is its area?",
        "Compute the sum of the first 20 positive integers.",
        "If 4 workers build a wall in 12 days, how many days will 6 workers take at the same rate?",
        "What is 15% of 240?",
        "Simplify the fraction 84/126 to lowest terms.",
        "A jar holds 3 red, 5 blue, and 2 green marbles. What is the probability of drawing a blue marble?",
        "What is the hypotenuse of a right triangle with legs 9 and 12?",
        "Convert 68 degrees Fahrenheit to Celsius.",
        "If log10(x) = 3.5, roughly what is x to the nearest integer?",
        "Find the greatest common divisor of 48 and 180.",
        "A shirt originally costs $80 and is discounted by 25%, then taxed 10%. What is the final price?",
        "How many permutations are there of the letters in the word 'CODE'?",
        "If a sequence starts 2, 6, 18, 54, ..., what is the 6th term?",
        "Solve: 2/3 + 3/4 - 1/6.",
        "What is the area of a circle with radius 7 (use pi = 3.14159)?",
        "A car depreciates 20% each year. If worth $20,000 now, what is it worth after 2 years?",
        "Find the median of [14, 3, 9, 22, 7, 11, 5].",
        "If x^2 - 5x + 6 = 0, what are the roots?",
        "How many minutes are in 3.75 hours?",
        "What is 2^10 - 3^5?",
        "A tank fills at 6 L/min and drains at 2 L/min. Starting empty, how long to reach 100 L?",
    ]
    for i, q in enumerate(math_qs):
        prompts.append({"id": f"math_{i:02d}", "domain": "math", "prompt": q})

    # 25 Python coding
    code_qs = [
        "Write a Python function `is_palindrome(s)` ignoring spaces and case.",
        "Write a Python function `fib(n)` returning the nth Fibonacci number iteratively.",
        "Write a Python function `flatten(lst)` that recursively flattens nested lists.",
        "Write a Python function `two_sum(nums, target)` returning indices in O(n) time.",
        "Write a Python function `merge_intervals(intervals)` that merges overlapping intervals.",
        "Write a Python function `top_k_frequent(nums, k)` returning the k most frequent elements.",
        "Write a Python function `is_valid_parens(s)` checking balanced (), [], {}.",
        "Write a Python function `lru_cache_dict` using OrderedDict with get and put.",
        "Write a Python function `transpose(matrix)` for a 2D list.",
        "Write a Python function `gcd(a, b)` using Euclid's algorithm.",
        "Write a Python function `chunk_list(lst, size)` splitting into equal chunks.",
        "Write a Python function `longest_common_prefix(strs)`.",
        "Write a Python function `count_vowels(s)` returning a dict of vowel counts.",
        "Write a Python function `binary_search_left(arr, target)` returning leftmost insertion index.",
        "Write a Python function `rotate_list(lst, k)` rotating right by k steps.",
        "Write a Python function `group_anagrams(words)`.",
        "Write a Python function `prime_factors(n)` returning a sorted list of prime factors.",
        "Write a Python function `running_sum(nums)`.",
        "Write a Python function `invert_dict(d)` grouping keys with identical values into lists.",
        "Write a Python function `levenshtein(a, b)` computing edit distance.",
        "Write a Python function `unique_preserve_order(seq)`.",
        "Write a Python function `parse_csv_line(line)` handling simple quoted fields.",
        "Write a Python function `moving_average(values, window)`.",
        "Write a Python function `matrix_multiply(A, B)` without numpy.",
        "Write a Python function `max_subarray_sum(nums)` using Kadane's algorithm.",
    ]
    for i, q in enumerate(code_qs):
        prompts.append({"id": f"code_{i:02d}", "domain": "code", "prompt": q})

    # 25 factual & reasoning QA
    qa_qs = [
        "Explain in two sentences why seasons occur on Earth.",
        "What is the difference between RAM and storage (SSD)?",
        "Why do metals feel colder than wood at the same room temperature?",
        "Name the three main stages of the water cycle and define each briefly.",
        "Explain how a hash table achieves O(1) average lookup.",
        "What is the difference between TCP and UDP?",
        "If all roses are flowers and some flowers fade quickly, must some roses fade quickly? Explain.",
        "Why is the sky blue during the day and red at sunset?",
        "What is the difference between precision and recall in classification?",
        "Why does ice float on liquid water?",
        "What is the difference between a process and a thread?",
        "Explain the principle behind public-key cryptography briefly.",
        "What causes tides in Earth's oceans?",
        "Compare gradient descent with Newton's method in one short paragraph.",
        "Why do airplanes generate lift?",
        "What is the difference between mitosis and meiosis?",
        "Explain the concept of supply and demand equilibrium briefly.",
        "Why is matrix multiplication generally not commutative?",
        "What does the ACID acronym stand for in databases?",
        "Explain why vaccination creates herd immunity.",
        "What is the difference between authentication and authorization?",
        "Why do stars appear to twinkle while planets usually do not?",
        "Briefly explain overfitting vs underfitting in machine learning.",
        "What is the difference between latency and throughput?",
        "Why do leaves change color in autumn?",
    ]
    for i, q in enumerate(qa_qs):
        prompts.append({"id": f"qa_{i:02d}", "domain": "qa", "prompt": q})

    # 25 strict JSON/format instructions
    fmt_qs = [
        "Return ONLY valid JSON with keys 'name', 'age', 'city' for a fictional doctor named Elena aged 34 living in Boston.",
        "List exactly 4 primary culinary herbs as a bulleted list with no intro or outro.",
        "Summarize what a GPU does in strictly 1 sentence containing at most 18 words.",
        "Output a valid JSON array of the first 5 prime numbers.",
        "Write a 3-line haiku about debugging code. Output only the haiku.",
        "Return ONLY valid JSON with keys 'language' ('Python'), 'typed' (false), 'years' (30).",
        "List 3 benefits of version control numbered 1. 2. 3., each under 8 words.",
        "Give the capital of Japan, France, and Brazil in CSV format with header country,capital.",
        "Reply with ONLY the word YES or NO: Is 97 a prime number?",
        "Return a JSON object mapping 'small', 'medium', 'large' to integers 10, 50, 100.",
        "Write exactly 2 sentences about solar energy. Do not use the letter 'x'.",
        "List 5 HTTP status codes and one-word meanings as JSON.",
        "Convert 'Hello World' to uppercase and lowercase on two separate lines, nothing else.",
        "Return ONLY valid JSON containing a boolean key 'valid': true and list key 'items': ['a','b','c'].",
        "Write a markdown table with 2 columns (Metric, Unit) and 3 rows for speed, memory, power.",
        "Name 3 sorting algorithms separated strictly by semicolons on one line.",
        "Reply with a single integer only: how many days are in a leap year?",
        "Output a JSON object with keys 'title', 'rating' (1-5), 'tags' (list of 2 strings) for a sci-fi book.",
        "Write exactly 3 words describing the ocean.",
        "List the months starting with the letter J, comma-separated, no period.",
        "Return ONLY valid JSON with key 'fibonacci' holding the first 7 Fibonacci numbers starting at 0.",
        "Output two lines: first line 'OK', second line 'DONE'. Nothing else.",
        "Give one synonym for each: fast, big, bright, formatted as key=value pairs separated by spaces.",
        "Write a single Python dictionary literal mapping weekdays Mon-Wed to 1-3.",
        "Respond strictly with valid JSON: {'status': 'ready', 'code': 200} using double quotes.",
    ]
    for i, q in enumerate(fmt_qs):
        prompts.append({"id": f"fmt_{i:02d}", "domain": "format", "prompt": q})

    return prompts


def run_greedy_bank(model, tokenizer, out_path: str) -> Dict[str, Any]:
    prompts = build_100_prompts()
    records = []
    t0 = time.time()
    for i, item in enumerate(prompts):
        try:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": item["prompt"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except Exception:
            text = item["prompt"]
        inp = tokenizer(text, add_special_tokens=False, return_tensors="pt").to("cuda")
        with torch.no_grad():
            out = model.generate(
                **inp,
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_ids = out[0][inp["input_ids"].shape[1] :].cpu().tolist()
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        records.append({
            "id": item["id"],
            "domain": item["domain"],
            "prompt": item["prompt"],
            "formatted_prompt": text,
            "gen_ids": gen_ids,
            "gen_text": gen_text,
        })
        if (i + 1) % 25 == 0:
            print(f"  [greedy] {i + 1}/{len(prompts)} done ({time.time() - t0:.1f}s)", flush=True)
    save_json({"model": str(model.config._name_or_path), "records": records}, out_path)
    return {"num_prompts": len(records), "elapsed_sec": round(time.time() - t0, 1)}


SRC_DIR = os.path.dirname(os.path.abspath(__file__))
LM_EVAL_LAUNCH = os.path.join(SRC_DIR, "_lm_eval_launch.py")


def run_lm_eval_subprocess(model_id: str, out_dir: str, cwd: str | None = None) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    summary: Dict[str, Any] = {}
    if os.path.exists(model_id):
        norm_model_id = (
            os.path.relpath(model_id, cwd).replace("\\", "/")
            if cwd is not None
            else model_id.replace("\\", "/")
        )
    else:
        norm_model_id = model_id

    runs = [
        {
            "name": "mc_suite",
            "cmd": [
                sys.executable, LM_EVAL_LAUNCH,
                "--model", "hf",
                "--model_args", f"pretrained={norm_model_id},trust_remote_code=True,dtype=bfloat16",
                "--tasks", "arc_easy,arc_challenge,piqa,winogrande",
                "--batch_size", "auto",
                "--seed", "42",
                "--log_samples",
                "--output_path", os.path.join(out_dir, "mc_suite"),
            ],
        },
        {
            "name": "hellaswag",
            "cmd": [
                sys.executable, LM_EVAL_LAUNCH,
                "--model", "hf",
                "--model_args", f"pretrained={norm_model_id},trust_remote_code=True,dtype=bfloat16",
                "--tasks", "hellaswag",
                "--limit", "500",
                "--batch_size", "auto",
                "--seed", "42",
                "--log_samples",
                "--output_path", os.path.join(out_dir, "hellaswag"),
            ],
        },
        {
            "name": "mmlu",
            "cmd": [
                sys.executable, LM_EVAL_LAUNCH,
                "--model", "hf",
                "--model_args", f"pretrained={norm_model_id},trust_remote_code=True,dtype=bfloat16",
                "--tasks", "mmlu",
                "--limit", "15",
                "--batch_size", "auto",
                "--seed", "42",
                "--log_samples",
                "--output_path", os.path.join(out_dir, "mmlu"),
            ],
        },
        {
            "name": "gsm8k_ifeval",
            "cmd": [
                sys.executable, LM_EVAL_LAUNCH,
                "--model", "hf",
                "--model_args", f"pretrained={norm_model_id},trust_remote_code=True,dtype=bfloat16",
                "--tasks", "gsm8k,ifeval",
                "--limit", "80",
                "--gen_kwargs", "max_gen_toks=384",
                "--apply_chat_template",
                "--fewshot_as_multiturn",
                "--batch_size", "8",
                "--seed", "42",
                "--log_samples",
                "--output_path", os.path.join(out_dir, "gsm8k_ifeval"),
            ],
        },
    ]

    for r in runs:
        print(f"[04] Running lm-eval {r['name']}...", flush=True)
        t0 = time.time()
        proc = subprocess.run(r["cmd"], capture_output=False, cwd=cwd)
        elapsed = round(time.time() - t0, 1)
        if proc.returncode != 0:
            # Retry gsm8k_ifeval without --fewshot_as_multiturn if version quirk
            if r["name"] == "gsm8k_ifeval":
                print("[04] Retrying gsm8k_ifeval without --fewshot_as_multiturn/--apply_chat_template...", flush=True)
                cmd2 = [c for c in r["cmd"] if c not in ("--fewshot_as_multiturn", "--apply_chat_template")]
                proc = subprocess.run(cmd2, capture_output=False, cwd=cwd)
        summary[r["name"]] = {"returncode": proc.returncode, "elapsed_sec": elapsed, "results": {}}
        if proc.returncode == 0:
            sub_dir = r["cmd"][r["cmd"].index("--output_path") + 1]
            json_files = sorted(glob.glob(os.path.join(sub_dir, "**", "results_*.json"), recursive=True))
            if json_files:
                with open(json_files[-1], "r", encoding="utf-8") as f:
                    data = json.load(f)
                for task_name, task_res in data.get("results", {}).items():
                    summary[r["name"]]["results"][task_name] = task_res
                print(f"  [lm-eval {r['name']}] parsed {len(summary[r['name']]['results'])} tasks in {elapsed}s", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", default="/content/runs/phase1/04_baseline_capabilities.json")
    parser.add_argument("--refs-out", default="/content/runs/phase1/baseline_greedy_refs.json")
    parser.add_argument("--lm-eval-dir", default="/content/runs/phase1/lm_eval")
    parser.add_argument("--skip-lm-eval", action="store_true")
    args = parser.parse_args()

    t_start = time.time()
    set_seed(42)
    lm_eval_summary = {}
    if not args.skip_lm_eval:
        lm_eval_summary = run_lm_eval_subprocess(args.model, args.lm_eval_dir)

    print("[04] Loading model for NIAH + 100-prompt greedy reference bank...", flush=True)
    model, tokenizer = load_model_and_tokenizer(args.model)

    print("[04] Running Single-Needle & 4-Key Multi-Needle NIAH (1K..16K)...", flush=True)
    niah = run_niah_suite(
        model,
        tokenizer,
        lengths=[1024, 2048, 4096, 8192, 16384],
        depths=[0.1, 0.3, 0.5, 0.7, 0.9],
        trials=2,
    )

    print("[04] Generating 100-prompt frozen greedy reference bank...", flush=True)
    greedy_meta = run_greedy_bank(model, tokenizer, args.refs_out)

    out = {
        "model": args.model,
        "elapsed_sec": round(time.time() - t_start, 1),
        "lm_eval": lm_eval_summary,
        "niah": niah,
        "greedy_bank_meta": greedy_meta,
    }
    save_json(out, args.out)
    print(f"[04] Done in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
