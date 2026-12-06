"""Combine sharded label parts into one parquet (never overwrites; writes LATEST_<scope>.json).
  python scripts/merge_labels.py --scope all --num-shards 4      (tags from env, like run_scoring.py)
Takes the newest part per shard for the current rubric/claims/pairs tags; refuses if a shard is missing or a
site appears twice.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402
from causaltrace.io_utils import atomic_write_json, now_iso  # noqa: E402

if __name__ == "__main__":
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", default="all", choices=["all", "pilot"])
    ap.add_argument("--num-shards", type=int, required=True)
    a = ap.parse_args()
    tag = f"{C.VERSION_TAGS['rubric']}__{C.VERSION_TAGS['claims']}__{C.VERSION_TAGS['pairs']}"
    d = C.DATA / "labels"
    parts = []
    for s in range(a.num_shards):
        pat = re.compile(rf"^sites__{a.scope}__{re.escape(tag)}__shard{s:02d}of{a.num_shards:02d}__.*\.parquet$")
        c = sorted(p for p in d.iterdir() if pat.match(p.name))
        if not c:
            sys.exit(f"missing shard {s}/{a.num_shards} for tag {tag}")
        parts.append(c[-1])
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    dup = df.duplicated(["query_id", "site_id"]).sum()
    if dup:
        sys.exit(f"{dup} duplicated sites across shards")
    name = f"sites__{a.scope}__{tag}__{now_iso()[:19].replace(':', '')}.parquet"
    df.to_parquet(d / name, index=False)
    atomic_write_json(d / f"LATEST_{a.scope}.json", {"file": name, "n_rows": len(df), "created": now_iso(),
                                                     "merged_from": [p.name for p in parts]})
    print(f"wrote {d / name}: {len(df)} rows from {len(parts)} shards; valid {int(df['site_valid'].sum())}")
