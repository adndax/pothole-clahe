#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PLAN="${1:?pemakaian: scripts/kaggle_push.sh \"tune E1:0 E3:0 E2:0 darkness S1:0 S3:0 S2:0\"}"
USERNAME="$(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')"
DATASET="$USERNAME/pothole-clahe"
KERNEL="$USERNAME/pothole-clahe-train"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/dataset/backend" "$STAGE/kernel"
pax -rwl api configs scripts src requirements.txt data/interim/night data/interim/day "$STAGE/dataset/backend"
if [ -d results ]; then
  pax -rwl -s ':^results/smoke.*::' results "$STAGE/dataset/backend"
fi
find "$STAGE/dataset" -name __pycache__ -type d -prune -exec rm -rf {} +

cat > "$STAGE/dataset/dataset-metadata.json" <<JSON
{"title": "pothole-clahe", "id": "$DATASET", "licenses": [{"name": "other"}]}
JSON

if kaggle datasets status "$DATASET" >/dev/null 2>&1; then
  kaggle datasets version -p "$STAGE/dataset" -r zip -m "$PLAN"
else
  kaggle datasets create -p "$STAGE/dataset" -r zip
fi

until kaggle datasets status "$DATASET" 2>/dev/null | grep -q ready; do
  echo "menunggu dataset $DATASET diproses Kaggle..."
  sleep 15
done

python3 - "$PLAN" "$STAGE/kernel/kaggle_train.ipynb" <<'PY'
import json, sys
plan, target = sys.argv[1], sys.argv[2]
notebook = json.load(open("notebooks/kaggle_train.ipynb"))
notebook["cells"][1]["source"] = [f'PLAN = "{plan}"\n']
json.dump(notebook, open(target, "w"), indent=1, ensure_ascii=False)
PY

cat > "$STAGE/kernel/kernel-metadata.json" <<JSON
{
  "id": "$KERNEL",
  "title": "pothole-clahe-train",
  "code_file": "kaggle_train.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": ["$DATASET"]
}
JSON

kaggle kernels push -p "$STAGE/kernel"
echo "notebook berjalan di https://www.kaggle.com/code/$KERNEL"
echo "cek status: kaggle kernels status $KERNEL"
