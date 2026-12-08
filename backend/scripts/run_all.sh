#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DEVICE="${DEVICE:-0}"
OUTPUTS_ZIP="${OUTPUTS_ZIP:-}"
SMOKE_FLAG=""
if [ "${SMOKE:-0}" = "1" ]; then
  SMOKE_FLAG="--smoke"
fi

if [ "$#" -eq 0 ]; then
  echo "pemakaian: scripts/run_all.sh LANGKAH..."
  echo "langkah: tune | darkness | timing | EXP[:SEED[,SEED...]]"
  echo "contoh : scripts/run_all.sh tune E1:0 E3:0 E2:0 darkness S1:0 S3:0 S2:0"
  exit 1
fi

package_outputs() {
  if [ -n "$OUTPUTS_ZIP" ]; then
    rm -f "$OUTPUTS_ZIP"
    zip -qr "$OUTPUTS_ZIP" results configs/experiments.yaml -x "results/smoke/*" "*/eval/*"
    echo "[paket] $OUTPUTS_ZIP diperbarui"
  fi
}

for step in "$@"; do
  echo "=== $step ==="
  case "$step" in
    tune)
      python -m src.tune_clahe --device "$DEVICE" $SMOKE_FLAG
      ;;
    darkness)
      python -m src.data.build_variants --dataset day --variants raw --levels L0 L1 L2 L3 L4 --darkness-report
      ;;
    timing)
      python -m src.timing --device "$DEVICE" --label gpu-kaggle --weights-source results
      ;;
    *)
      experiment="${step%%:*}"
      seeds="0"
      if [ "$step" != "$experiment" ]; then
        seeds="${step#*:}"
      fi
      python -m src.train --exp "$experiment" --seed ${seeds//,/ } --device "$DEVICE" $SMOKE_FLAG
      ;;
  esac
  package_outputs
done
