import time, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

mid = "LiquidAI/LFM3-1.7B"
tok = AutoTokenizer.from_pretrained(mid, trust_remote_code=True)
inp = tok("Solve for x: 3x + 7 = 28. Give the answer.", return_tensors="pt")["input_ids"].to("cuda")
seq = torch.randint(1000, 50000, (1, 512), device="cuda")

results = {}
for name, dt in [("bf16", torch.bfloat16), ("fp16", torch.float16)]:
    m = AutoModelForCausalLM.from_pretrained(mid, trust_remote_code=True, dtype=dt, device_map="cuda", use_kernels=False)
    m.eval()
    with torch.no_grad():
        lg = m(input_ids=seq, use_cache=False).logits.float()
        finite = bool(torch.isfinite(lg).all().item())
        torch.cuda.synchronize()
        t0 = time.time()
        g = m.generate(input_ids=inp, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        dt_gen = time.time() - t0
    txt = tok.decode(g[0, inp.shape[1]:], skip_special_tokens=True)
    results[name] = (lg.cpu(), finite, dt_gen, txt)
    print(f"[{name}] finite={finite} gen64={dt_gen:.2f}s ({64/dt_gen:.1f} tok/s) | txt={repr(txt[:120])}", flush=True)
    del m
    torch.cuda.empty_cache()

a, b = results["bf16"][0], results["fp16"][0]
pa = F.softmax(a.reshape(-1, a.shape[-1]), dim=-1)
kl = (pa * (F.log_softmax(a.reshape(-1, a.shape[-1]), dim=-1) - F.log_softmax(b.reshape(-1, b.shape[-1]), dim=-1))).sum(-1).clamp(min=0).mean().item()
print(f"[cmp bf16 vs fp16] max_abs_diff={(a-b).abs().max().item():.5f} mean_kl={kl:.6f}", flush=True)
