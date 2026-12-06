#!/usr/bin/env bash
# Sync local code -> Babel compute node (never the login node for work; ssh -J only hops through it).
set -euo pipefail
REMOTE=${CT_REMOTE:?set CT_REMOTE=user@compute-node}
ROOT=${CT_ROOT:?set CT_ROOT to the project root on the cluster}
JUMP=${CT_JUMP:-babel}
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cd "$HERE"
python3 - <<'PY'
import json, subprocess, datetime
def g(*a):
    try: return subprocess.check_output(["git", *a], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return None
json.dump({"head": g("rev-parse", "HEAD"), "status_porcelain": g("status", "--porcelain"),
           "synced_at": datetime.datetime.utcnow().isoformat() + "Z"}, open("GIT_INFO.json", "w"), indent=1)
PY
rsync -a --delete --exclude .git --exclude __pycache__ --exclude .env --exclude ".env.*" --exclude "*.env" --exclude secrets/ -e "ssh -o BatchMode=yes -J $JUMP" \
  "$HERE/" "${REMOTE}:${ROOT}/causaltrace/"
echo "synced to ${REMOTE}"
