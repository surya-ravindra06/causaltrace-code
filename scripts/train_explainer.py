"""Train the source-influence explainer (phase 2). Qwen3-*-Base + LoRA, last-token pooling, 3 heads:
  T1 (Huber on the standardized T1, weighted by the site's inverse sampling variance), T2 (Huber, standardized),
  influential (BCE). Input format: causaltrace/explainer/fmt.py (shared with DPO candidate scoring).

  --holdout fold:K    train on folds != K, predict fold K          (5-fold CV grouped by source survey)
  --holdout split:test train on the train split, predict the test split
  --holdout none      train on everything, save the model for DPO candidate scoring
Outputs: DATA/phase2/explainer/runs/<tag>/{preds.jsonl, config.json, train_log.jsonl[, model/]}
Run in $P/envs/train on one GPU.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from causaltrace.explainer.fmt import MAX_LEN, build_input_ids  # noqa: E402

DATA = Path(os.environ.get("CT_DATA", Path(__file__).resolve().parents[2] / "data"))
EXP = DATA / "phase2" / "explainer"


class Explainer(nn.Module):
    def __init__(self, base, hidden):
        super().__init__()
        self.base = base
        self.head = nn.Linear(hidden, 3)  # [T1_z, T2_z, influential_logit]

    def forward(self, ids):
        out = self.base(input_ids=ids, output_hidden_states=False)
        h = out.last_hidden_state[:, -1].float()
        return self.head(h)


def load_model(name, lora_r, grad_ckpt=True):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    base = AutoModel.from_pretrained(name, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    if grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    cfg = LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, bias="none",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    base = get_peft_model(base, cfg)
    return tok, Explainer(base, base.config.hidden_size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    ap.add_argument("--w-t1", type=float, default=1.0)
    ap.add_argument("--w-t2", type=float, default=1.0)
    ap.add_argument("--w-inf", type=float, default=1.0)
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N training examples")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    rows = [json.loads(l) for l in open(EXP / "sites.jsonl")]
    kind, _, val = a.holdout.partition(":")
    if kind == "fold":
        tr = [r for r in rows if r["fold"] != int(val)]; te = [r for r in rows if r["fold"] == int(val)]
    elif kind == "split":
        tr = [r for r in rows if r["split"] != val]; te = [r for r in rows if r["split"] == val]
    elif kind == "none":
        tr, te = rows, []
    else:
        raise SystemExit(f"bad --holdout {a.holdout}")
    if a.limit:
        tr = tr[: a.limit]; te = te[: max(a.limit // 4, 1)] if te else te
    tag = a.tag or f"{Path(a.model).name}__{a.holdout.replace(':', '_')}"
    out = EXP / "runs" / tag
    out.mkdir(parents=True, exist_ok=True)
    # target standardization from the TRAINING rows only
    t1 = np.array([r["T1"] for r in tr]); t2 = np.array([r["T2"] for r in tr])
    norm = dict(t1_mean=float(t1.mean()), t1_std=float(t1.std() + 1e-8), t2_mean=float(t2.mean()),
                t2_std=float(t2.std() + 1e-8), pos_rate=float(np.mean([r["influential"] for r in tr])))
    cfg = dict(vars(a), tag=tag, n_train=len(tr), n_test=len(te), norm=norm, started=time.strftime("%Y-%m-%dT%H:%M:%S"),
               slurm_job=os.environ.get("SLURM_JOB_ID"), host=os.uname().nodename)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(json.dumps(cfg), flush=True)

    dev = "cuda"
    tok, model = load_model(a.model, a.lora_r)
    model.to(dev)
    enc = lambda r: build_input_ids(tok, r["question"], r["trajectory"], r["title"], r["text"], a.max_len)
    tr_ids = [enc(r) for r in tr]
    te_ids = [enc(r) for r in te]
    print(f"tokens/example train: mean {np.mean([len(x) for x in tr_ids]):.0f} max {max(len(x) for x in tr_ids)}",
          flush=True)
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": a.lr},
                             {"params": model.head.parameters(), "lr": a.head_lr}], weight_decay=0.0)
    n_steps = math.ceil(len(tr) * a.epochs / a.accum)
    warm = max(1, int(0.05 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(n_steps, 1)))))
    pos_w = torch.tensor((1 - norm["pos_rate"]) / max(norm["pos_rate"], 1e-3), device=dev)
    log = open(out / "train_log.jsonl", "w")
    model.train()
    order, step, seen, t0, run = [], 0, 0, time.time(), []
    total = int(len(tr) * a.epochs)
    while seen < total:
        if not order:
            order = list(range(len(tr))); random.shuffle(order)
        i = order.pop()
        r = tr[i]
        ids = torch.tensor([tr_ids[i]], device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o = model(ids)[0]
        o = o.float()  # head output is bf16 under autocast; losses in fp32
        y1 = (r["T1"] - norm["t1_mean"]) / norm["t1_std"]; y2 = (r["T2"] - norm["t2_mean"]) / norm["t2_std"]
        l1 = F.huber_loss(o[0], torch.tensor(y1, device=dev)) * r["T1_weight"]
        l2 = F.huber_loss(o[1], torch.tensor(y2, device=dev))
        l3 = F.binary_cross_entropy_with_logits(o[2], torch.tensor(float(r["influential"]), device=dev), pos_weight=pos_w)
        loss = (a.w_t1 * l1 + a.w_t2 * l2 + a.w_inf * l3) / a.accum
        loss.backward()
        run.append([l1.item(), l2.item(), l3.item()])
        seen += 1
        if seen % a.accum == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 10 == 0 or step == n_steps:
                m = np.mean(run, axis=0); run = []
                rec = dict(step=step, of=n_steps, seen=seen, l_t1=round(m[0], 4), l_t2=round(m[1], 4),
                           l_inf=round(m[2], 4), lr=sched.get_last_lr()[0], elapsed_s=round(time.time() - t0))
                log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
    model.eval()
    if te:
        with open(out / "preds.jsonl", "w") as fh, torch.no_grad():
            for r, x in zip(te, te_ids):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = model(torch.tensor([x], device=dev))[0].float().cpu().numpy()
                fh.write(json.dumps(dict(site_id=r["site_id"], query_id=r["query_id"],
                                         pred_T1=float(o[0] * norm["t1_std"] + norm["t1_mean"]),
                                         pred_T2=float(o[1] * norm["t2_std"] + norm["t2_mean"]),
                                         pred_inf=float(1 / (1 + math.exp(-o[2]))))) + "\n")
    if kind == "none":
        model.base.save_pretrained(out / "model" / "lora")
        torch.save(model.head.state_dict(), out / "model" / "head.pt")
        tok.save_pretrained(out / "model" / "lora")
    cfg["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S"); cfg["train_seconds"] = round(time.time() - t0)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
