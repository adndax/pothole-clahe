#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

USERNAME="$(python3 -c 'import json, os; print(json.load(open(os.path.expanduser("~/.kaggle/kaggle.json")))["username"])')"
KERNEL="$USERNAME/pothole-clahe-train"
DOWNLOAD="$(mktemp -d)"
trap 'rm -rf "$DOWNLOAD"' EXIT

kaggle kernels status "$KERNEL"
kaggle kernels output "$KERNEL" -p "$DOWNLOAD"
unzip -oq "$DOWNLOAD/outputs.zip" -d .
find results -name metrics.json | sort
grep -A4 "^  clahe:" configs/experiments.yaml
