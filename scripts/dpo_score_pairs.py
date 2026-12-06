"""Step-level DPO data, part 2 (phase 2): score candidates, build pair sets. Train env, one GPU.

Source eligibility: new to the prefix (not already returned earlier in the trajectory) AND not survey-flagged
(review-like title AND source-rubric similarity >= the threshold fixed on the explainer data, meta.json).
Source rewards  : explainer pred_T1 and pred_T2 (final explainer, trained on all sites), similarity to the
                  question (Qwen3-Embedding-0.6B, same pooling as the labels stage).
Action value    : V(a) = sum of R(d) over the eligible sources of the candidate's search results.
Pairs (per state): search candidates grouped by (tool, number of eligible sources) [--no-match-count: by tool only,
                  largest group]; in the group with the largest gap, chosen = argmax V, rejected = argmin V (distinct
                  responses, V_max > V_min). Keep the top third of states by gap. Count matching (2026-12-04) because
                  with V a sum, unmatched pairs mostly prefer returning MORE sources (partial data: 98.6% of
                  similarity pairs, 66% of pred_T2 pairs).
  pairs_<reward>.jsonl for reward in {pred_T1, pred_T2, similarity} + pairs_random.jsonl (same states as the
  gate-selected explainer reward, random orientation of two distinct same-tool candidates).
Writes DATA/phase2/dpo/{scores/<state_id>.json, scores.jsonl, pairs_*.jsonl, pairs_meta.json}

Modes: --shard i --num-shards N (score only; per-state files, resumable, re-scored if the candidate file changed),
       --pairs-only (build pair sets from the score files), default = score everything then build pairs.
       --check K: compare prefix-cached scoring with the plain full forward on K candidates, then exit.
Speed: sources of one candidate share question + trajectory, so that prefix is run once and its KV cache is reused
for a batch of source suffixes (ids identical to build_input_ids; checked with --check).
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace.explainer.fmt import build_input_ids, build_input_parts, is_review_title, trajectory_of  # noqa: E402

DATA = Path(os.environ.get("CT_DATA", Path(__file__).resolve().parents[2] / "data"))
EXP = DATA / "phase2" / "explainer"
OUT = DATA / "phase2" / "dpo"
HF_EMB = "Qwen/Qwen3-Embedding-0.6B"


def load_explainer(run_dir, base_name):
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(run_dir / "model" / "lora")
    base = AutoModel.from_pretrained(base_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    m = PeftModel.from_pretrained(base, run_dir / "model" / "lora").cuda().eval()
    head = torch.nn.Linear(m.config.hidden_size, 3)
    head.load_state_dict(torch.load(run_dir / "model" / "head.pt"))
    return tok, m, head.cuda().eval()


class Embedder:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(HF_EMB, padding_side="left")
        self.m = AutoModel.from_pretrained(HF_EMB, torch_dtype=torch.float16).cuda().eval()

    def __call__(self, texts, bs=64):
        out = []
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            with torch.no_grad():
                h = self.m(**b).last_hidden_state[:, -1]
            out.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1024))


@torch.no_grad()
def explain_full(tok, model, head, question, traj, srcs):
    out = []
    for x in srcs:
        ids = build_input_ids(tok, question, traj, x.get("title") or "", x.get("text") or "")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = head(model(input_ids=torch.tensor([ids], device="cuda")).last_hidden_state[:, -1].float())
        out.append(o[0].float().cpu().numpy())
    return out


@torch.no_grad()
def explain_cached(tok, model, head, question, traj, srcs, bs=8):
    parts = [build_input_parts(tok, question, traj, x.get("title") or "", x.get("text") or "") for x in srcs]
    out = [None] * len(srcs)
    groups = {}
    for i, (p, _) in enumerate(parts):
        groups.setdefault(tuple(p), []).append(i)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    for p, idx in groups.items():
        P = len(p)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pkv = model(input_ids=torch.tensor([list(p)], device="cuda"), use_cache=True).past_key_values
        for j in range(0, len(idx), bs):
            chunk = idx[j:j + bs]; B = len(chunk)
            L = max(len(parts[i][1]) for i in chunk)
            ids = torch.full((B, L), pad, dtype=torch.long, device="cuda")
            am = torch.zeros((B, P + L), dtype=torch.long, device="cuda"); am[:, :P] = 1
            for r, i in enumerate(chunk):
                sfx = parts[i][1]
                ids[r, :len(sfx)] = torch.tensor(sfx, device="cuda"); am[r, P:P + len(sfx)] = 1
            cache = copy.deepcopy(pkv)
            cache.batch_repeat_interleave(B)
            pos = torch.arange(P, P + L, device="cuda").unsqueeze(0).expand(B, -1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hs = model(input_ids=ids, attention_mask=am, past_key_values=cache, position_ids=pos,
                           use_cache=True).last_hidden_state
                last = torch.tensor([len(parts[i][1]) - 1 for i in chunk], device="cuda")
                o = head(hs[torch.arange(B, device="cuda"), last].float())
            for r, i in enumerate(chunk):
                out[i] = o[r].float().cpu().numpy()
        del pkv
    return out


def score_state(cf, c, s, q, ctx):
    tok, model, head, emb, norm, meta, rub_e = (ctx[k] for k in ("tok", "model", "head", "emb", "norm", "meta", "rub_e"))
    if q["query_id"] not in rub_e:
        rub_e[q["query_id"]] = emb([" ".join(x["rubric_item"] for x in q["rubric"])])[0]
    qe = emb([s["question"]])[0]
    traj0 = trajectory_of(s["prefix"])
    recs = []
    for cand in c["candidates"]:
        rec = dict(state_id=c["state_id"], cand=cand["cand"], kind=cand.get("kind"), tool_name=cand.get("tool_name"),
                   response=cand.get("response"))
        if cand.get("kind") != "search":
            recs.append(rec); continue
        srcs = cand.get("sources") or []
        texts = [((x.get("title") or "") + "\n" if x.get("title") else "") + (x.get("text") or "") for x in srcs]
        e = emb(texts) if texts else np.zeros((0, 1024))
        traj = traj0 + (cand["response"] or "") + (cand.get("tool_output_text") or "")
        per = []
        for x, ei in zip(srcs, e):
            flag = is_review_title(x.get("title") or "") and float(ei @ rub_e[q["query_id"]]) >= meta["survey_sim_threshold"]
            per.append(dict(snippet_id=x.get("snippet_id"), new=bool(x.get("new_to_prefix")), survey_flag=bool(flag),
                            eligible=bool(x.get("new_to_prefix")) and not flag, sim=float(ei @ qe)))
        el_i = [k for k, d in enumerate(per) if d["eligible"]]
        if el_i:
            outs = explain_cached(tok, model, head, s["question"], traj, [srcs[k] for k in el_i])
            for k, o in zip(el_i, outs):
                per[k].update(pred_T1=float(o[0] * norm["t1_std"] + norm["t1_mean"]),
                              pred_T2=float(o[1] * norm["t2_std"] + norm["t2_mean"]),
                              pred_inf=float(1 / (1 + math.exp(-float(o[2])))))
        el = [per[k] for k in el_i]
        rec.update(sources=per, n_eligible=len(el), V_pred_T1=sum(d["pred_T1"] for d in el),
                   V_pred_T2=sum(d["pred_T2"] for d in el), V_similarity=sum(d["sim"] for d in el))
        recs.append(rec)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--explainer-run", default="Qwen3-4B-Base__none")
    ap.add_argument("--base-model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--gate-reward", default=None, help="pred_T1 | pred_T2 (default: read eval__<model>.json)")
    ap.add_argument("--keep-frac", type=float, default=1 / 3)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--pairs-only", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--partial", action="store_true", help="pairs from the states scored so far -> pairs_<name>__partial.jsonl (smoke tests only)")
    ap.add_argument("--no-match-count", dest="match_count", action="store_false",
                    help="pair across different numbers of eligible sources (original design; length-confounded)")
    ap.add_argument("--loop", action="store_true", help="keep scoring new candidate files until no sampler job remains")
    a = ap.parse_args()
    meta = json.loads((EXP / "meta.json").read_text())
    gate_reward = a.gate_reward or json.loads((EXP / f"eval__{Path(a.base_model).name}.json").read_text())["gate"]["reward"]
    assert gate_reward in ("pred_T1", "pred_T2"), f"gate says no RL: {gate_reward}"
    qmeta = {}
    for f in [DATA / "queries.jsonl", DATA / "phase2" / "queries_dpo_states.jsonl"]:
        for l in open(f):
            q = json.loads(l); qmeta[q["query_id"]] = q
    states = {json.loads(l)["state_id"]: json.loads(l) for l in open(OUT / "states.jsonl")}
    cand_files = sorted((OUT / "candidates").glob("*.json"))
    sdir = OUT / "scores"
    sdir.mkdir(exist_ok=True)
    if not a.pairs_only:
        ctx = dict(emb=Embedder(), rub_e={}, meta=meta)
        ctx["tok"], ctx["model"], ctx["head"] = load_explainer(EXP / "runs" / a.explainer_run, a.base_model)
        ctx["norm"] = json.loads((EXP / "runs" / a.explainer_run / "config.json").read_text())["norm"]
        if a.check:
            diffs = []
            for cf in cand_files[: a.check]:
                c = json.loads(cf.read_text()); s = states[c["state_id"]]
                for cand in c["candidates"]:
                    if cand.get("kind") != "search" or not cand.get("sources"):
                        continue
                    traj = trajectory_of(s["prefix"]) + (cand["response"] or "") + (cand.get("tool_output_text") or "")
                    t0 = time.time(); A = explain_full(ctx["tok"], ctx["model"], ctx["head"], s["question"], traj, cand["sources"]); t1 = time.time()
                    B = explain_cached(ctx["tok"], ctx["model"], ctx["head"], s["question"], traj, cand["sources"]); t2 = time.time()
                    d = np.abs(np.array(A) - np.array(B)).max(axis=0)
                    diffs.append(d)
                    print(json.dumps(dict(state=c["state_id"], n=len(A), full_s=round(t1 - t0, 2), cached_s=round(t2 - t1, 2),
                                          maxabs_head_out=[round(float(v), 4) for v in d])), flush=True)
            print("CHECK max abs diff over all (T1_z, T2_z, logit):", np.max(diffs, axis=0).tolist())
            return
        t0, n_done = time.time(), 0
        while True:
          mine = [cf for cf in cand_files if zlib.crc32(cf.name.encode()) % a.num_shards == a.shard]  # stable as files appear
          n_pass = 0
          for cf in mine:
            try:
                c = json.loads(cf.read_text())
            except FileNotFoundError:  # removed for resampling meanwhile
                continue
            sp = sdir / cf.name
            if sp.exists() and json.loads(sp.read_text()).get("cand_created") == c.get("created"):
                continue
            s = states[c["state_id"]]
            recs = score_state(cf, c, s, qmeta[s["query_id"]], ctx)
            tmp = sp.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(dict(state_id=c["state_id"], cand_created=c.get("created"), recs=recs)))
            os.replace(tmp, sp)
            n_done += 1; n_pass += 1
            if n_done % 25 == 0:
                print(json.dumps(dict(shard=a.shard, done=n_done, of=len(mine), s_per_state=round((time.time() - t0) / n_done, 2))), flush=True)
          print(f"[{time.strftime('%H:%M:%S')}] pass: scored {n_pass} new states (total {n_done}; shard {a.shard}/{a.num_shards}, {len(mine)} files)", flush=True)
          if not a.loop:
              break
          sampling = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%j"], capture_output=True,
                                    text=True).stdout
          if n_pass == 0 and "dposample" not in sampling:
              break
          if n_pass == 0:
              time.sleep(300)
          cand_files = sorted((OUT / "candidates").glob("*.json"))
        if a.score_only or a.num_shards > 1:
            return
    scores, missing = [], 0
    for cf in cand_files:
        sp = sdir / cf.name
        c_created = json.loads(cf.read_text()).get("created")
        if not sp.exists() or json.loads(sp.read_text()).get("cand_created") != c_created:
            missing += 1; continue
        scores += json.loads(sp.read_text())["recs"]
    assert missing == 0 or a.partial, f"{missing} candidate files without current scores: run the scoring shards first"
    sfx = "__partial" if a.partial else ""
    if a.partial:
        print(f"PARTIAL: {missing} candidate files not scored yet are skipped", flush=True)
    with open(OUT / f"scores{sfx}.jsonl", "w") as f:
        for r in scores:
            f.write(json.dumps(r) + "\n")
    # ---- pairs
    by_state = {}
    for r in scores:
        by_state.setdefault(r["state_id"], []).append(r)
    rng = random.Random(20261204)
    pair_sets, info = {}, {}
    for reward in ("pred_T1", "pred_T2", "similarity"):
        cand_pairs = []
        for sid, rs in by_state.items():
            groups = {}
            for r in rs:
                if r["kind"] != "search":
                    continue
                if a.match_count:  # same tool AND same number of eligible sources: V differs only by WHICH sources
                    if r["n_eligible"] >= 1:
                        groups.setdefault((r["tool_name"], r["n_eligible"]), []).append(r)
                else:  # V = 0 when nothing new/eligible is returned: a legitimately bad action
                    groups.setdefault(r["tool_name"], []).append(r)
            best = None
            for g in groups.values():
                g = list({r["response"]: r for r in g}.values())  # distinct responses only
                if len(g) < 2:
                    continue
                hi = max(g, key=lambda r: r[f"V_{reward}"]); lo = min(g, key=lambda r: r[f"V_{reward}"])
                gap = hi[f"V_{reward}"] - lo[f"V_{reward}"]
                if a.match_count:
                    if best is None or gap > best[2]:
                        best = (hi, lo, gap)
                elif best is None or len(g) > best[3]:  # unmatched: the largest same-tool group
                    best = (hi, lo, gap, len(g))
            if best is None:
                continue
            hi, lo, gap = best[:3]
            if gap > 0:
                cand_pairs.append(dict(state_id=sid, chosen=hi["response"], rejected=lo["response"], gap=gap,
                                       tool_name=hi["tool_name"], V_chosen=hi[f"V_{reward}"], V_rejected=lo[f"V_{reward}"],
                                       cand_chosen=hi["cand"], cand_rejected=lo["cand"],
                                       n_src_chosen=len(hi.get("sources") or []), n_src_rejected=len(lo.get("sources") or []),
                                       n_elig_chosen=hi["n_eligible"], n_elig_rejected=lo["n_eligible"]))
        cand_pairs.sort(key=lambda p: -p["gap"])
        keep = cand_pairs[: max(1, int(round(len(cand_pairs) * a.keep_frac)))]
        pair_sets[reward] = keep
        info[reward] = dict(n_states_with_pairs=len(cand_pairs), n_kept=len(keep),
                            min_gap_kept=keep[-1]["gap"] if keep else None,
                            # length confound diagnostics: does the reward mostly prefer returning MORE sources?
                            frac_chosen_more_eligible=float(np.mean([p["n_elig_chosen"] > p["n_elig_rejected"] for p in keep])) if keep else None,
                            frac_equal_eligible=float(np.mean([p["n_elig_chosen"] == p["n_elig_rejected"] for p in keep])) if keep else None,
                            mean_eligible_chosen=float(np.mean([p["n_elig_chosen"] for p in keep])) if keep else None,
                            mean_eligible_rejected=float(np.mean([p["n_elig_rejected"] for p in keep])) if keep else None)
    rand = []
    for p in pair_sets[gate_reward]:
        rs = [r for r in by_state[p["state_id"]] if r["kind"] == "search" and r["tool_name"] == p["tool_name"]
              and (not a.match_count or r["n_eligible"] == p["n_elig_chosen"])]
        rs = list({r["response"]: r for r in rs}.values())
        x, y = rng.sample(rs, 2)
        rand.append(dict(state_id=p["state_id"], chosen=x["response"], rejected=y["response"], gap=None,
                         tool_name=p["tool_name"], cand_chosen=x["cand"], cand_rejected=y["cand"]))
    pair_sets["random"] = rand
    info["random"] = dict(n_kept=len(rand), states="same as " + gate_reward)
    for name, ps in pair_sets.items():
        with open(OUT / f"pairs_{name}{sfx}.jsonl", "w") as f:
            for p in ps:
                f.write(json.dumps(dict(p, prompt_ref=p["state_id"])) + "\n")
    n_c = sum(len(json.loads(cf.read_text())["candidates"]) for cf in cand_files)
    pm = dict(gate_reward=gate_reward, n_states_sampled=len(cand_files), n_candidates=n_c,
              kinds={k: sum(r["kind"] == k for r in scores) for k in {r["kind"] for r in scores}},
              survey_flag_rate=float(np.mean([d["survey_flag"] for r in scores for d in r.get("sources", [])] or [0])),
              new_rate=float(np.mean([d["new"] for r in scores for d in r.get("sources", [])] or [0])), pairs=info,
              explainer_run=a.explainer_run, keep_frac=a.keep_frac, match_count=a.match_count)
    (OUT / f"pairs_meta{sfx}.json").write_text(json.dumps(pm, indent=1))
    print(json.dumps(pm, indent=1))


if __name__ == "__main__":
    main()
