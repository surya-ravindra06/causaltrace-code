"""Phase 2 progress + problem scan (one screen). dr_agent env or any python3 with the repo on the path.
Prints lines starting with RUNS / DPO / EXPL / PROBLEM / EVENT so a monitor can grep them.
State for "new problem" detection lives in DATA/locks/p2mon/.
"""
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402

D = C.DATA
STATE = D / "locks" / "p2mon"
STATE.mkdir(parents=True, exist_ok=True)


def runs_summary(rd: Path, qfile: Path):
    n_q = sum(1 for _ in open(qfile)) if qfile.exists() else 0
    st, words, calls = {}, [], []
    for idx in glob.glob(str(rd / "*" / "index.json")):
        try:
            e = json.load(open(idx)).get("base")
        except Exception:
            continue
        if not e:
            continue
        s = e["status"] + ("" if e["status"] == "ok" or e.get("final") else "(retrying)")
        st[s] = st.get(s, 0) + 1
    return n_q, st


def main():
    q = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%j:%T:%N"],
                       capture_output=True, text=True).stdout.split()
    print("JOBS", " ".join(sorted(q)))
    sets = [("dpo_states", D / "phase2/dpo_states/runs", D / "phase2/queries_dpo_states.jsonl")]
    for sd in sorted(glob.glob(str(D / "phase2/eval/*/runs"))):
        sets.append((f"eval/{Path(sd).parent.name}", Path(sd), D / "phase2/queries_test_mini.jsonl"))
    for name, rd, qf in sets:
        n_q, st = runs_summary(rd, qf)
        print(f"RUNS {name}: {sum(st.values())}/{n_q} {st}")
    cd = D / "phase2/dpo/candidates"
    if (D / "phase2/dpo/states.jsonl").exists():
        n_s = sum(1 for _ in open(D / "phase2/dpo/states.jsonl"))
        print(f"DPO candidates {len(list(cd.glob('*.json'))) if cd.exists() else 0}/{n_s} states")
    for m in sorted(glob.glob(str(D / "phase2/dpo/models/*/train_log.jsonl"))):
        lines = open(m).read().splitlines()
        print(f"DPO train {Path(m).parent.name}: {lines[-1] if lines else 'started'}")
    for t in sorted(glob.glob(str(D / "phase2/explainer/runs/*/train_log.jsonl"))):
        lines = open(t).read().splitlines()
        done = (Path(t).parent / "preds.jsonl").exists() or (Path(t).parent / "model").exists()
        print(f"EXPL {Path(t).parent.name}: {'DONE ' if done else ''}{lines[-1] if lines else 'started'}")
    # problems in phase 2 job logs changed in the last 20 min
    now = time.time()
    pats = {"Traceback": r"Traceback", "health": r"services failed health check", "token": r"sync token mismatch",
            "oom": r"CUDA out of memory|OutOfMemoryError", "credits": r"Not enough credits"}
    logs = glob.glob(str(D / "logs/slurm/ct_ev_*.out")) + glob.glob(str(D / "logs/slurm/ct_p2*.out")) + \
        glob.glob(str(D / "logs/phase2/*.log"))
    for lf in logs:
        if now - os.path.getmtime(lf) > 1200:
            continue
        txt = open(lf, errors="ignore").read()
        for k, p in pats.items():
            n = len(re.findall(p, txt))
            sf = STATE / (Path(lf).name + "." + k)
            old = int(sf.read_text()) if sf.exists() else 0
            if n > old:
                print(f"PROBLEM {Path(lf).name}: {k} x{n - old}")
                sf.write_text(str(n))
        for ev in re.findall(r"\[ev\] DONE \S+|DONE \{.*?\}|^DONE.*$", txt, re.M)[-1:]:
            print(f"EVENT {Path(lf).name}: {ev[:120]}")
    # Serper credit errors inside phase 2 MCP logs
    for ml in glob.glob(str(D / "logs/slurm/*_restart*/mcp*.log")):
        if now - os.path.getmtime(ml) > 1200:
            continue
        n = open(ml, errors="ignore").read().count("Not enough credits")
        sf = STATE / (ml.replace("/", "_") + ".credits")
        old = int(sf.read_text()) if sf.exists() else 0
        if n > old:
            print(f"PROBLEM serper_credits {ml.split('/')[-2]}: x{n - old}")
            sf.write_text(str(n))


if __name__ == "__main__":
    main()
