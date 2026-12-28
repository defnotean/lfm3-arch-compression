import os, sys, gc, torch
sys.path.insert(0, "/content/src")
from common import load_model_and_tokenizer
from surgery import apply_operator_bypass, apply_protected_obs, compute_protected_obs_solutions, model_stats
from export_checkpoint import export_compressed_lfm3, verify_reloaded_checkpoint
import importlib.util
spec = importlib.util.spec_from_file_location("p08", "/content/src/08_phase3_heal_distill.py")
p08 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p08)

m, tok = load_model_and_tokenizer()
prot_obs = compute_protected_obs_solutions(m, torch.zeros((4, 8), dtype=torch.long), cache_path="/content/runs/phase3/protected_obs.pt")
p_info = apply_protected_obs(m, prot_obs, 30, variant="prot_obs")
apply_operator_bypass(m, [18])
st = model_stats(m)
print("SMOKE stats:", st, flush=True)
n_w = p08.attach_surgical_lora(m, r=64, alpha=128.0)
print("SMOKE lora wrapped:", n_w, flush=True)
p08.merge_surgical_lora(m)
print("SMOKE merge OK!", flush=True)
exp_info = export_compressed_lfm3(
    m, tok, "/content/models/_smoke_export",
    intermediate_sizes=p_info["intermediate_sizes"],
    bypass_operator_layers=[18],
    mlp_w2_bias=True,
    recipe_meta={"smoke": True, "stats": st},
)
print("SMOKE export OK:", exp_info, flush=True)
del m; gc.collect(); torch.cuda.empty_cache()
vr = verify_reloaded_checkpoint("/content/models/_smoke_export", expected_params=st["total_unique_params"])
print("SMOKE RELOAD RESULT:", vr, flush=True)
import shutil
shutil.rmtree("/content/models/_smoke_export", ignore_errors=True)
print("ALL MERGE + EXPORT + RELOAD CHECKS PASSED!", flush=True)
