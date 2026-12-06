"""Step-level DPO on DR-Tulu-8B with LoRA (phase 2). Train env, one GPU (80 GB preferred, 48 GB works).

Data  : DATA/phase2/dpo/pairs_<name>.jsonl (+ states.jsonl for the exact prompt strings).
Loss  : standard DPO, -log sigmoid(beta * [(log pi(c) - log ref(c)) - (log pi(r) - log ref(r))]), summed log-probs
        over the ACTION tokens only (the sampled thought + tool call; prompt tokens masked). No EOS is appended:
        an action is followed by a tool output in the real loop, never by end-of-sequence (TRL would add one).
Ref   : the same weights with the LoRA adapter disabled; reference log-probs precomputed once.
Memory: logits computed only at action positions (full-vocab logits over a 12k-token prompt would be ~7 GB).
Output: DATA/phase2/dpo/models/<name>/{lora/, merged/ (full bf16 model for vLLM), train_log.jsonl, config.json}
        merged/ keeps DR Tulu's generation_config.json (top_k=20 server default) so decoding is unchanged.
"""
import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

DATA = Path(os.environ.get("CT_DATA", Path(__file__).resolve().parents[2] / "data"))
OUT = DATA / "phase2" / "dpo"
BASE = "rl-research/DR-Tulu-8B"
REV = "80181f15805fe8532efe24ec233717678fd66588"


def seq_logp(model, prompt_ids, comp_ids, dev):
    """Sum of log p(completion | prompt) using the backbone + lm_head only at completion positions."""
    ids = torch.tensor([prompt_ids + comp_ids], device=dev)
    core = model.get_base_model().model if hasattr(model, "get_base_model") else model.model
    lm_head = model.get_base_model().lm_head if hasattr(model, "get_base_model") else model.lm_head
    h = core(input_ids=ids).last_hidden_state[0]
    n_p, n_c = len(prompt_ids), len(comp_ids)
    hs = h[n_p - 1: n_p - 1 + n_c]  # positions predicting each completion token
    logits = lm_head(hs).float()
    tgt = torch.tensor(comp_ids, device=dev)
    return torch.gather(F.log_softmax(logits, -1), 1, tgt[:, None]).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", required=True, help="pred_T1 | pred_T2 | similarity | random")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--accum", type=int, default=16)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--max-comp-tokens", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default=None, help="output dir name under models/ (default: --pairs)")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    states = {}
    for l in open(OUT / "states.jsonl"):
        s = json.loads(l); states[s["state_id"]] = s["prefix"]
    pairs = [json.loads(l) for l in open(OUT / f"pairs_{a.pairs}.jsonl")]
    random.Random(1).shuffle(pairs)
    if a.limit:
        pairs = pairs[: a.limit]
    n_val = max(1, int(len(pairs) * a.val_frac))
    val, tr = pairs[:n_val], pairs[n_val:]
    out = OUT / "models" / (a.tag or a.pairs)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(BASE, revision=REV)
    enc = lambda t: tok(t, add_special_tokens=False)["input_ids"]
    data = []
    for p in pairs:
        pi = enc(states[p["state_id"]])
        data.append((pi, enc(p["chosen"])[: a.max_comp_tokens], enc(p["rejected"])[: a.max_comp_tokens]))
    tr_d, val_d = data[n_val:], data[:n_val]
    cfg = dict(vars(a), base=BASE, revision=REV, n_train=len(tr_d), n_val=len(val_d),
               prompt_tokens_mean=float(np.mean([len(x[0]) for x in data])),
               prompt_tokens_max=int(max(len(x[0]) for x in data)), slurm_job=os.environ.get("SLURM_JOB_ID"),
               host=os.uname().nodename, started=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (out / "config.json").write_text(json.dumps(cfg, indent=1)); print(json.dumps(cfg), flush=True)
    dev = "cuda"
    model = AutoModelForCausalLM.from_pretrained(BASE, revision=REV, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(dev)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none",
                                             task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                                                             "up_proj", "down_proj"]))
    # reference log-probs (adapter disabled), once; cached so a preempted/requeued job does not recompute them
    model.eval()
    ck = out / "ckpt"
    ref_p = out / "ref_logps.json"
    t0 = time.time()
    if ref_p.exists() and json.loads(ref_p.read_text())["n"] == len(data):
        ref = [tuple(x) for x in json.loads(ref_p.read_text())["ref"]]
        print("reference log-probs loaded from cache", flush=True)
    else:
        ref = []
        with torch.no_grad(), model.disable_adapter():
            for pi, c, r in data:
                ref.append((seq_logp(model, pi, c, dev).item(), seq_logp(model, pi, r, dev).item()))
        ref_p.write_text(json.dumps(dict(n=len(data), ref=ref)))
        print(f"reference log-probs done in {time.time() - t0:.0f}s", flush=True)
    ref_tr, ref_val = ref[n_val:], ref[:n_val]

    def evaluate():
        model.eval(); acc, marg = [], []
        with torch.no_grad():
            for (pi, c, r), (rc, rr) in zip(val_d, ref_val):
                d = (seq_logp(model, pi, c, dev).item() - rc) - (seq_logp(model, pi, r, dev).item() - rr)
                acc.append(d > 0); marg.append(a.beta * d)
        model.train()
        return float(np.mean(acc)), float(np.mean(marg))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    total = int(len(tr_d) * a.epochs); n_steps = math.ceil(total / a.accum); warm = max(1, int(0.1 * n_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(n_steps, 1)))))
    order, seen, step, run = [], 0, 0, []
    t_prev = 0.0
    if (ck / "state.pt").exists():  # resume (checkpoint written every 10 optimizer steps, at a step boundary)
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        st = torch.load(ck / "state.pt", weights_only=False)
        set_peft_model_state_dict(model, load_file(ck / "adapter.safetensors", device=dev))
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        order, seen, step, t_prev = st["order"], st["seen"], st["step"], st["elapsed"]
        random.setstate(st["py_rng"]); np.random.set_state(st["np_rng"]); torch.set_rng_state(st["torch_rng"])
        torch.cuda.set_rng_state(st["cuda_rng"])
        lines = [l for l in open(out / "train_log.jsonl") if json.loads(l).get("step", 0) <= step]
        log = open(out / "train_log.jsonl", "w"); log.writelines(lines); log.flush()
        print(f"resumed at step {step} (seen {seen})", flush=True)
    else:
        log = open(out / "train_log.jsonl", "w")
        va, vm = evaluate()
        log.write(json.dumps(dict(step=0, val_acc=va, val_margin=vm)) + "\n"); print("step 0 val", va, vm, flush=True)

    def save_ckpt():
        from peft import get_peft_model_state_dict
        from safetensors.torch import save_file
        ck.mkdir(exist_ok=True)
        save_file({k: v.contiguous() for k, v in get_peft_model_state_dict(model).items()}, ck / "adapter.tmp")
        torch.save(dict(opt=opt.state_dict(), sched=sched.state_dict(), order=order, seen=seen, step=step,
                        elapsed=t_prev + time.time() - t0, py_rng=random.getstate(), np_rng=np.random.get_state(),
                        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), ck / "state.tmp")
        os.replace(ck / "adapter.tmp", ck / "adapter.safetensors"); os.replace(ck / "state.tmp", ck / "state.pt")

    model.train()
    t0 = time.time()
    while seen < total:
        if not order:
            order = list(range(len(tr_d))); random.shuffle(order)
        i = order.pop()
        (pi, c, r), (rc, rr) = tr_d[i], ref_tr[i]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lc = seq_logp(model, pi, c, dev)
            lr_ = seq_logp(model, pi, r, dev)
        z = a.beta * ((lc - rc) - (lr_ - rr))
        loss = -F.logsigmoid(z) / a.accum
        loss.backward()
        run.append([loss.item() * a.accum, float(z.item() > 0), z.item()])
        seen += 1
        if seen % a.accum == 0 or seen == total:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            m = np.mean(run, axis=0); run = []
            rec = dict(step=step, of=n_steps, seen=seen, loss=round(m[0], 4), acc=round(m[1], 3),
                       margin=round(m[2], 4), lr=sched.get_last_lr()[0], elapsed_s=round(t_prev + time.time() - t0))
            if step % 10 == 0 or step == n_steps:
                rec["val_acc"], rec["val_margin"] = evaluate()
            log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            if step % 10 == 0 and step < n_steps:
                save_ckpt()
    model.save_pretrained(out / "lora")
    cfg["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S"); cfg["train_seconds"] = round(t_prev + time.time() - t0)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    if not a.no_merge:
        merged = model.merge_and_unload()
        md = out / "merged"
        if md.exists():
            shutil.rmtree(md)
        merged.save_pretrained(md, safe_serialization=True, max_shard_size="5GB")
        tok.save_pretrained(md)
        from huggingface_hub import hf_hub_download
        shutil.copy(hf_hub_download(BASE, "generation_config.json", revision=REV), md / "generation_config.json")
        print("merged ->", md, flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
