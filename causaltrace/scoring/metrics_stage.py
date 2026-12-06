"""Pairwise distances + site labels for v1 metrics T1, T2, T4, T5, T7 (spec section 7).

Per site: A = valid keep runs at the site's step, B = valid delete runs for the site, S = sham runs (pilot).
Stored for every site: all raw per-run values and all per-pair values (pairs/{qid}/{site_id}__{tag}.json),
so T3/T6 or alternative statistics can be added later without re-running anything.
"""
import itertools
import math
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import config as C
from ..io_utils import now_iso, read_json, write_new_json


# ------------------------------------------------------------------ models (lazy)
class Models:
    def __init__(self, device="cuda"):
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device = torch, device
        nli = C.SCORING["nli_model"]
        self.nli_tok = AutoTokenizer.from_pretrained(nli)
        self.nli = AutoModelForSequenceClassification.from_pretrained(nli, torch_dtype=torch.float16).to(device).eval()
        lab = {v.lower(): int(k) for k, v in self.nli.config.id2label.items()}
        self.entail_idx = lab["entailment"]
        emb = C.SCORING["embed_model"]
        self.emb_tok = AutoTokenizer.from_pretrained(emb, padding_side="left")
        self.emb = AutoModel.from_pretrained(emb, torch_dtype=torch.float16).to(device).eval()

    def embed(self, texts: List[str], bs: int = 64) -> np.ndarray:
        torch = self.torch
        out = []
        for i in range(0, len(texts), bs):
            b = self.emb_tok(texts[i:i + bs], padding=True, truncation=True, max_length=512, return_tensors="pt").to(self.device)
            with torch.no_grad():
                h = self.emb(**b).last_hidden_state[:, -1]  # last-token pooling (left padding)
            out.append(torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 1024), dtype=np.float32)

    def entail(self, premises: List[str], hyps: List[str], bs: int = 128) -> np.ndarray:
        torch = self.torch
        probs = []
        for i in range(0, len(premises), bs):
            b = self.nli_tok(premises[i:i + bs], hyps[i:i + bs], padding=True, truncation=True, max_length=512,
                             return_tensors="pt").to(self.device)
            with torch.no_grad():
                p = torch.softmax(self.nli(**b).logits.float(), dim=-1)[:, self.entail_idx]
            probs.append(p.cpu().numpy())
        return np.concatenate(probs) if probs else np.zeros(0)


# ------------------------------------------------------------------ claim matching
class ClaimMatcher:
    def __init__(self, models: Models):
        self.m = models
        self.emb_cache: Dict[str, np.ndarray] = {}
        self.match_cache: Dict[tuple, dict] = {}

    def embs(self, run_id: str, claims: List[str]) -> np.ndarray:
        if run_id not in self.emb_cache:
            self.emb_cache[run_id] = self.m.embed(claims) if claims else np.zeros((0, 1))
        return self.emb_cache[run_id]

    def matched(self, x_id, x_claims, y_id, y_claims) -> dict:
        """claim c in X is matched in Y if some top-k-similar claim in Y entails c (p >= thr)."""
        key = (x_id, y_id)
        if key in self.match_cache:
            return self.match_cache[key]
        if not x_claims or not y_claims:
            r = {"n_x": len(x_claims), "matched": 0, "flags": [False] * len(x_claims), "max_p": [0.0] * len(x_claims)}
            self.match_cache[key] = r
            return r
        ex, ey = self.embs(x_id, x_claims), self.embs(y_id, y_claims)
        sims = ex @ ey.T
        k = min(C.SCORING["match_top_k"], len(y_claims))
        top = np.argsort(-sims, axis=1)[:, :k]
        prem, hyp, owner = [], [], []
        for i, row in enumerate(top):
            for j in row:
                prem.append(y_claims[j]); hyp.append(x_claims[i]); owner.append(i)
        p = self.m.entail(prem, hyp)
        maxp = np.zeros(len(x_claims))
        for o, pp in zip(owner, p):
            maxp[o] = max(maxp[o], pp)
        flags = (maxp >= C.SCORING["nli_threshold"]).tolist()
        r = {"n_x": len(x_claims), "matched": int(sum(flags)), "flags": flags, "max_p": maxp.round(4).tolist()}
        self.match_cache[key] = r
        return r

    def drift(self, a_id, a_claims, b_id, b_claims) -> dict:
        if not a_claims and not b_claims:
            return {"drift": 0.0, "P": None, "R": None, "F1": None}
        if not a_claims or not b_claims:
            return {"drift": 1.0, "P": None, "R": None, "F1": None}
        mxy = self.matched(a_id, a_claims, b_id, b_claims)
        myx = self.matched(b_id, b_claims, a_id, a_claims)
        P, R = mxy["matched"] / mxy["n_x"], myx["matched"] / myx["n_x"]
        F1 = 0.0 if P + R == 0 else 2 * P * R / (P + R)
        return {"drift": 1 - F1, "P": P, "R": R, "F1": F1}


# ------------------------------------------------------------------ permutation tests
def perm_score_test(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Exact two-sided permutation test on mean difference (all C(nA+nB, nA) relabelings)."""
    a, b = list(a), list(b)
    if len(a) < 1 or len(b) < 1:
        return None
    pool, na = a + b, len(a)
    obs = abs(np.mean(a) - np.mean(b))
    cnt = tot = 0
    for idx in itertools.combinations(range(len(pool)), na):
        s = set(idx)
        xa = [pool[i] for i in idx]
        xb = [pool[i] for i in range(len(pool)) if i not in s]
        tot += 1
        cnt += abs(np.mean(xa) - np.mean(xb)) >= obs - 1e-12
    return cnt / tot


def pair_stat(D: np.ndarray, A: List[int], B: List[int]) -> Optional[float]:
    ab = [D[i, j] for i in A for j in B]
    aa = [D[i, j] for i, j in itertools.combinations(A, 2)]
    if not ab or not aa:
        return None
    return float(np.mean(ab) - np.mean(aa))


def perm_pair_test(D: np.ndarray, na: int, nb: int):
    """D: symmetric distance matrix over pooled runs (first na = A, rest = B).
    Returns (p_two_sided, p_one_sided). Spec: "the same [as T1]" -> two-sided |stat| is used for the label;
    one-sided (stat >= observed, i.e. cross-arm distance larger than the noise floor) is stored as well."""
    n = na + nb
    obs = pair_stat(D, list(range(na)), list(range(na, n)))
    if obs is None:
        return None, None
    c2 = c1 = tot = 0
    for idx in itertools.combinations(range(n), na):
        A = list(idx)
        B = [i for i in range(n) if i not in idx]
        s = pair_stat(D, A, B)
        if s is None:
            continue
        tot += 1
        c2 += abs(s) >= abs(obs) - 1e-12
        c1 += s >= obs - 1e-12
    return (c2 / tot, c1 / tot) if tot else (None, None)


def jaccard_dist(x: set, y: set) -> float:
    if not x and not y:
        return 0.0
    return 1 - len(x & y) / len(x | y)
