"""One input format for the explainer, used identically for training (deletion sites) and for scoring DPO
candidates. Input = question + the most recent part of the agent trajectory up to and including the tool output
that contains the source + the source itself. Truncation keeps the head (question) and the source intact and cuts
the trajectory from the LEFT (oldest steps go first).
"""
import re

MAX_LEN = 8192          # tokens per example (speed/memory trade-off on 48 GB GPUs; most step prefixes fit)
SOURCE_MAX_TOKENS = 600  # S2 snippets / Serper results are short; cap pathological ones
ASSISTANT_TAG = "<|im_start|>assistant\n"

REVIEW_RE = re.compile(r"\b(review|survey|overview|meta-?analys[ie]s|systematic|state[- ]of[- ]the[- ]art|"
                       r"perspectives?|advances in|recent (?:progress|developments|advances)|trends in|primer|"
                       r"tutorial|handbook|encyclopedia)\b", re.I)


def trajectory_of(prefix: str) -> str:
    """Assistant part of a DR Tulu prompt string (system/user chat header removed)."""
    i = prefix.rfind(ASSISTANT_TAG)
    return prefix[i + len(ASSISTANT_TAG):] if i >= 0 else prefix


def source_block(title: str, text: str) -> str:
    title = (title or "").strip()
    return (f"Title: {title}\n" if title else "") + (text or "").strip()


def build_input_ids(tok, question: str, trajectory: str, title: str, text: str, max_len: int = MAX_LEN):
    """Returns a list of token ids (no special chat template: a plain-text regression input)."""
    p, s = build_input_parts(tok, question, trajectory, title, text, max_len)
    return p + s


def build_input_parts(tok, question: str, trajectory: str, title: str, text: str, max_len: int = MAX_LEN):
    """(prefix ids, suffix ids) with prefix + suffix == the explainer input. The prefix (question + truncated
    trajectory) is identical for sources that share a trajectory unless truncation differs, so its KV cache can be
    reused across sources (scoring DPO candidates)."""
    head = f"Research question:\n{question.strip()}\n\nAgent trajectory so far (most recent part):\n"
    tail_hdr = "\n\nSource under consideration (returned in the last tool output above):\n"
    ask = "\n\nHow much does this source causally influence the agent's final answer?"
    h = tok(head, add_special_tokens=False)["input_ids"]
    s = tok(source_block(title, text), add_special_tokens=False)["input_ids"][:SOURCE_MAX_TOKENS]
    t2 = tok(tail_hdr, add_special_tokens=False)["input_ids"]
    a = tok(ask, add_special_tokens=False)["input_ids"]
    budget = max_len - len(h) - len(s) - len(t2) - len(a)
    tr = tok(trajectory, add_special_tokens=False)["input_ids"]
    if len(tr) > budget:
        tr = tr[len(tr) - max(budget, 0):]
    return h + tr, t2 + s + a


def is_review_title(title: str) -> bool:
    return bool(REVIEW_RE.search(title or ""))
