#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: sync_trees.sh user@host /path/to/key" >&2
  exit 2
fi

DEST="$1"
KEY="$2"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO="$(cd "$ROOT/.." && pwd)"
RSH="ssh -i ${KEY} -o StrictHostKeyChecking=accept-new"

ssh -i "$KEY" -o StrictHostKeyChecking=accept-new "$DEST" "mkdir -p ~/class7 ~/class8"

rsync -az -e "$RSH" \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  --exclude '.env' \
  "$REPO/class7/" \
  "$DEST:~/class7/"

rsync -az -e "$RSH" \
  --exclude '.venv' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  --exclude '.env' \
  --exclude '.terraform' \
  --exclude 'terraform.tfvars' \
  --exclude '*.tfstate' \
  --exclude '*.tfstate.*' \
  --exclude 'ansible/inventory/hosts.yml' \
  "$ROOT/" \
  "$DEST:~/class8/"
