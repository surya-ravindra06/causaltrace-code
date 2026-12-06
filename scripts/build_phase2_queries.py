"""Phase 2 query sets (2026-12-04), deterministic. Writes (never overwrites with different content):
  DATA/phase2/queries_test_mini.jsonl   all 776 ResearchQA test_mini questions (evaluation; untouched so far)
  DATA/phase2/queries_dpo_states.jsonl  1,000 extra questions for DPO decision states: drawn from full.parquet minus
                                        test_mini, test, valid and the 300 deletion-experiment queries;
                                        balanced over the 6 domains of the deletion experiment (B&E has only 5
                                        such questions and was excluded there too).
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402
from causaltrace.data import load_queries, source_survey  # noqa: E402

SEED = 20261204
N_DPO = 1000


def row(r, split):
    return dict(query_id=r["id"], domain=r["general_domain"], subdomain=r["subdomain"], field=r["field"],
                question=r["query"], date=str(r.get("date", "")),
                rubric=[{"rubric_item": x["rubric_item"], "type": list(x["type"]) if x.get("type") is not None else []}
                        for x in r["rubric"]],
                split=split, source_survey=source_survey(r["id"]), pilot=False)


def write(path: Path, rows):
    text = "".join(json.dumps(x, sort_keys=True) + "\n" for x in rows)
    if path.exists():
        assert path.read_text() == text, f"{path} exists with different content"
        print(f"{path}: unchanged ({len(rows)})")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"wrote {path}: {len(rows)}")


def main():
    raw = C.RAW_RQA
    full = pd.read_parquet(raw / "full.parquet")
    mini = pd.read_parquet(raw / "test_mini.parquet")
    excl = set(mini["id"]) | set(pd.read_parquet(raw / "test.parquet")["id"]) | \
        set(pd.read_parquet(raw / "valid.parquet")["id"]) | {q["query_id"] for q in load_queries()}
    out = C.DATA / "phase2"
    write(out / "queries_test_mini.jsonl", [row(r, "test_mini") for _, r in mini.sort_values("id").iterrows()])
    pool = full[~full["id"].isin(excl)]
    doms = sorted(d for d in pool["general_domain"].unique() if d not in C.SAMPLING["exclude_domains"])
    rng = random.Random(SEED)
    per = [N_DPO // len(doms) + (1 if i < N_DPO % len(doms) else 0) for i in range(len(doms))]
    rows = []
    for dom, n in zip(doms, per):
        ids = sorted(pool[pool["general_domain"] == dom]["id"])
        rng.shuffle(ids)
        sub = pool.set_index("id").loc[ids[:n]].reset_index()
        rows += [row(r, "dpo_states") for _, r in sub.iterrows()]
    rng.shuffle(rows)  # interleave domains so partial progress stays balanced
    write(out / "queries_dpo_states.jsonl", rows)
    print({d: sum(r["domain"] == d for r in rows) for d in doms}, "pool", len(pool))


if __name__ == "__main__":
    main()
