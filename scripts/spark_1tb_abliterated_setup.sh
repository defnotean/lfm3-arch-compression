#!/usr/bin/env bash
# Zero-OOM 1x DGX Spark (128 GB unified RAM, 1 TB SSD) setup for abliterated DeepSeek-V4.1-Flash-1214.
#
# Modes:
#   bash scripts/spark_1tb_abliterated_setup.sh --check     # read-only preflight
#   sudo bash scripts/spark_1tb_abliterated_setup.sh --download
#   sudo bash scripts/spark_1tb_abliterated_setup.sh --heal
#   sudo bash scripts/spark_1tb_abliterated_setup.sh --launch
set -euo pipefail

MODE="${1:---check}"
REPO="cheliai/DeepSeek-V4.1-Flash-1214-abliterated-EXL3-1.55bpw"
WORK_DIR="${WORK_DIR:-$HOME/dsv41_spark_1tb}"
MODEL_DIR="${MODEL_DIR:-$WORK_DIR/DeepSeek-V4.1-Flash-1214-abliterated-EXL3-1.55bpw}"
ENGRAM_DIR="${ENGRAM_DIR:-$WORK_DIR/engram_shards}"

export HF_HUB_DISABLE_XET=1
export EXL3_DSV4_BATCH_EAGER=1
export EXL3_DSV4_BATCH_GRAPH=1

say()  { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }
warn() { printf '   [WARN] %s\n' "$*"; }
ok()   { printf '   [OK]   %s\n' "$*"; }

smooth_unload_host() {
  say "Smoothly unloading desktop/page caches to prevent OOM"
  if [ "$(id -u)" -eq 0 ]; then
    systemctl stop gdm.service 2>/dev/null || true
    printf 'vm.watermark_boost_factor=0\n' > /etc/sysctl.d/90-watermark-boost.conf
    sysctl --system >/dev/null 2>&1 || true
    sync
    echo 1 > /proc/sys/vm/compact_memory || true
    echo 3 > /proc/sys/vm/drop_caches || true
    ok "RAM compacted, watermark_boost_factor=0, page caches dropped"
  else
    warn "Not running as root; skipping gdm stop & drop_caches"
  fi
  free -h || true
}

say "1x DGX Spark (128 GB / 1 TB) Preflight: $REPO"
ARCH="$(uname -m)"
[ "$ARCH" = "aarch64" ] && ok "aarch64 detected" || warn "Non-aarch64 host ($ARCH)"
FREE_GB="$(df -BG --output=avail "$HOME" | tail -1 | tr -dc '0-9')"
echo "   Free disk under \$HOME: ${FREE_GB} GB (direct mmap + in-place +0B heal needs ~350 GB; TensorFold duplicate packing needs ~680 GB)"
if [ "${FREE_GB:-0}" -lt 350 ]; then
  warn "Less than 350 GB free; clean old checkpoints before downloading $REPO + Engram shards 47-48."
fi
python3 -u -m src.deepseek.spark_abliterated_pipeline --stage preflight --work-dir "$WORK_DIR" --model-dir "$MODEL_DIR" --engram-dir "$ENGRAM_DIR"

case "$MODE" in
  --check)
    ok "Check complete (nothing modified)."
    ;;
  --download)
    smooth_unload_host
    python3 -u -m src.deepseek.spark_abliterated_pipeline --stage download --work-dir "$WORK_DIR" --model-dir "$MODEL_DIR" --engram-dir "$ENGRAM_DIR" --resume
    smooth_unload_host
    ;;
  --heal)
    smooth_unload_host
    python3 -u -m src.deepseek.spark_abliterated_pipeline --stage heal --work-dir "$WORK_DIR" --model-dir "$MODEL_DIR" --engram-dir "$ENGRAM_DIR" --resume
    smooth_unload_host
    ;;
  --launch)
    smooth_unload_host
    python3 -u -m src.deepseek.spark_abliterated_pipeline --stage speed-profile --work-dir "$WORK_DIR" --model-dir "$MODEL_DIR" --engram-dir "$ENGRAM_DIR"
    bash "$WORK_DIR/launch_spark_80toks.sh"
    ;;
  *)
    echo "Usage: $0 [--check|--download|--heal|--launch]" >&2
    exit 2
    ;;
esac
