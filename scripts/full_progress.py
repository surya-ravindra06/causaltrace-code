"""One-line progress of the full run (non-pilot queries): runs by arm/status, judged runs, batch store state.
  python scripts/full_progress.py            (plain python; no GPU, no heavy imports)
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402

qfile = C.DATA / "queries.jsonl"
pilot = {json.loads(l)["query_id"] for l in qfile.read_text().splitlines() if l.strip() and json.loads(l).get("pilot")}
n_q = sum(1 for l in qfile.read_text().splitlines() if l.strip()) - len(pilot)
arms, started, nsites = collections.Counter(), 0, 0
ok_ids = []
for d in sorted((C.DATA / "runs").iterdir()):
    if d.name in pilot or not (d / "index.json").exists():
        continue
    started += 1
    idx = json.loads((d / "index.json").read_text())
    for rid, e in idx.items():  # index keys are short run ids (base, t2__keep3, <site>__delete4)
        short = rid[len(d.name) + 2:] if rid.startswith(d.name + "__") else rid
        arm = e.get("arm") or ("base" if short == "base" else short.rsplit("__", 1)[-1].rstrip("0123456789"))
        arms[f"{arm}:{e['status']}"] += 1
        if e["status"] == "ok":
            ok_ids.append(f"{d.name}__{short}")
tags = C.VERSION_TAGS
judged = sum(1 for r in ok_ids if (C.DATA / "scores/rubric" / f"{r}__{tags['rubric']}.json").exists()
             and (C.DATA / "scores/claims" / f"{r}__{tags['claims']}.json").exists())
bdir = C.DATA / "judge_batch" / "main" / "batches"
bstates = collections.Counter(json.loads(p.read_text()).get("state") for p in bdir.glob("*.meta.json")) if bdir.exists() else {}
print(f"queries started {started}/{n_q} | runs ok {len(ok_ids)} | {dict(sorted(arms.items()))} | judged {judged} | "
      f"batches {dict(bstates)}")
