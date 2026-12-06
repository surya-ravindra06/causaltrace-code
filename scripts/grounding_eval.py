"""Citation grounding for phase 2 evaluation runs (local NLI, no Gemini). dr_agent env, one GPU.

DR Tulu answers cite as <cite id="cid-i[,cid-j]">statement</cite>; cid-i are snippet ids from search outputs.
Per run:
  cite_support_rate     = cited statements entailed by the concatenation of their cited snippets / cited statements
  grounded_sentence_rate= answer sentences (>= 5 words, cite tags stripped) containing >= 1 supported citation /
                          all such sentences   (uncited sentences count as ungrounded)
  n_cites, n_sentences, n_unresolved_ids (cited ids not found among the run's sources)
NLI: MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli (phase 1 model), premise truncated first (512 tokens),
entailment prob >= 0.5 (phase 1 threshold).
Writes DATA/phase2/eval/<system>/grounding.jsonl (one line per run) and prints the system means.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace import config as C  # noqa: E402
from causaltrace.io_utils import read_json  # noqa: E402

CITE_RE = re.compile(r'<cite id="([^"]*)">(.*?)</cite>', re.S)
SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def sentences(answer):
    out = []
    for para in re.split(r"\n+", answer):
        for s in SENT_RE.split(para):
            if len(CITE_RE.sub(lambda m: m.group(2), s).split()) >= 5:
                out.append(s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    name = C.SCORING["nli_model"]
    tok = AutoTokenizer.from_pretrained(name)
    nli = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=torch.float16).cuda().eval()
    ent = {v.lower(): int(k) for k, v in nli.config.id2label.items()}["entailment"]

    def entail(prem, hyp, bs=64):
        ps = []
        for i in range(0, len(prem), bs):
            b = tok(prem[i:i + bs], hyp[i:i + bs], padding=True, truncation="only_first", max_length=512,
                    return_tensors="pt").to("cuda")
            with torch.no_grad():
                ps.append(torch.softmax(nli(**b).logits.float(), -1)[:, ent].cpu().numpy())
        return np.concatenate(ps) if ps else np.zeros(0)

    for system in a.systems.split(","):
        ed = C.DATA / "phase2" / "eval" / system
        recs = []
        for idx_p in sorted((ed / "runs").glob("*/index.json")):
            idx = read_json(idx_p)
            if idx.get("base", {}).get("status") == "ok":
                recs.append(read_json(idx_p.parent / idx["base"]["file"]))
        rows = []
        for r in recs:
            snip = {}
            for st in r["steps"]:
                for s in st.get("sources") or []:
                    if s.get("snippet_id"):
                        snip[s["snippet_id"]] = ((s.get("title") or "") + "\n" + (s.get("text") or "")).strip()
            ans = r["final_answer_text"]
            cites = [(m.group(1), CITE_RE.sub(lambda x: x.group(2), m.group(2)).strip()) for m in CITE_RE.finditer(ans)]
            prem, hyp, unresolved = [], [], 0
            for ids, stmt in cites:
                texts = [snip[i.strip()] for i in ids.split(",") if i.strip() in snip]
                unresolved += sum(1 for i in ids.split(",") if i.strip() and i.strip() not in snip)
                prem.append("\n\n".join(texts) if texts else ""); hyp.append(stmt)
            p = entail(prem, hyp) if prem else np.zeros(0)
            supported = {stmt for (ids, stmt), pi, pr in zip(cites, p, prem) if pr and pi >= C.SCORING["nli_threshold"]}
            sents = sentences(ans)
            g = sum(1 for s in sents if any(CITE_RE.sub(lambda x: x.group(2), m.group(2)).strip() in supported
                                            for m in CITE_RE.finditer(s)))
            rows.append(dict(query_id=r["query_id"], run_id=r["run_id"], n_cites=len(cites),
                             n_supported=int(sum(1 for (ids, stmt), pi, pr in zip(cites, p, prem)
                                                 if pr and pi >= C.SCORING["nli_threshold"])),
                             cite_support_rate=(float(np.mean([(pi >= C.SCORING["nli_threshold"]) and bool(pr)
                                                               for pi, pr in zip(p, prem)])) if cites else None),
                             n_sentences=len(sents), n_grounded_sentences=g,
                             grounded_sentence_rate=(g / len(sents)) if sents else None,
                             n_unresolved_ids=unresolved, answer_words=len(ans.split()),
                             n_tool_calls=r["n_tool_calls_total"]))
        with open(ed / "grounding.jsonl", "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")
        m = lambda k: float(np.mean([x[k] for x in rows if x[k] is not None]))
        print(json.dumps(dict(system=system, n_runs=len(rows), cite_support_rate=m("cite_support_rate"),
                              grounded_sentence_rate=m("grounded_sentence_rate"), n_cites=m("n_cites"),
                              answer_words=m("answer_words"), n_tool_calls=m("n_tool_calls"))), flush=True)


if __name__ == "__main__":
    main()
