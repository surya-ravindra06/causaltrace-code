"""ResearchQA sampling + split (spec section 4). Field names verified on the HF parquet:
id, general_domain (7), subdomain, field (75), query, date, rubric[{rubric_item, type[], citation_metadata}].
Source survey = id prefix before the last "-s<N>" (no survey spans fields)."""
import random
import re
from collections import defaultdict

import pandas as pd

from . import config as C
from .io_utils import read_jsonl, write_jsonl_new


def source_survey(qid: str) -> str:
    m = re.match(r"^(.*)-s\d+$", qid)
    return m.group(1) if m else qid


def build_queries():
    S = C.SAMPLING
    full = pd.read_parquet(C.RAW_RQA / "full.parquet")
    mini = set(pd.read_parquet(C.RAW_RQA / "test_mini.parquet")["id"])
    pool = full[~full["id"].isin(mini)].copy()
    pool["source_survey"] = pool["id"].map(source_survey)
    domains = sorted(d for d in pool["general_domain"].unique() if d not in S["exclude_domains"])
    rng = random.Random(S["seed"])
    rows = []
    for dom in domains:
        sub = pool[pool["general_domain"] == dom].sort_values("id")
        ids = list(sub["id"])
        rng.shuffle(ids)
        chosen = sub.set_index("id").loc[ids[: S["n_per_domain"]]].reset_index()
        # grouped 80/20 split by source survey (deterministic)
        surveys = sorted(chosen["source_survey"].unique())
        rng.shuffle(surveys)
        n_test_target = round(len(chosen) * S["test_frac"])
        test_s, n_test = set(), 0
        for s in surveys:
            if n_test >= n_test_target:
                break
            test_s.add(s)
            n_test += int((chosen["source_survey"] == s).sum())
        for _, r in chosen.iterrows():
            rows.append(dict(
                query_id=r["id"], domain=r["general_domain"], subdomain=r["subdomain"], field=r["field"],
                question=r["query"], date=str(r.get("date", "")),
                rubric=[{"rubric_item": x["rubric_item"], "type": list(x["type"]) if x.get("type") is not None else []}
                        for x in r["rubric"]],
                split="test" if r["source_survey"] in test_s else "train", source_survey=r["source_survey"],
            ))
    # pilot = deterministic subset spread over domains
    by_dom = defaultdict(list)
    for r in rows:
        by_dom[r["domain"]].append(r)
    pilot, i = [], 0
    while len(pilot) < S["pilot_n"]:
        for dom in domains:
            if len(pilot) < S["pilot_n"] and i < len(by_dom[dom]):
                pilot.append(by_dom[dom][i]["query_id"])
        i += 1
    for r in rows:
        r["pilot"] = r["query_id"] in pilot
    # pilot queries first so shard 0 == pilot
    rows.sort(key=lambda r: (not r["pilot"], r["domain"], r["query_id"]))
    out = C.DATA / "queries.jsonl"
    if out.exists():
        old = read_jsonl(out)
        assert [r["query_id"] for r in old] == [r["query_id"] for r in rows], "queries.jsonl differs from config!"
        return old
    write_jsonl_new(out, rows)
    return rows


def load_queries():
    return read_jsonl(C.DATA / "queries.jsonl")
