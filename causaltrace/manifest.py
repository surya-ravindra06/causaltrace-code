"""manifest.json per batch: code versions, models, servers, decoding, prompt hashes, dates. Never overwritten."""
import hashlib
import json
import os
import uuid
import platform
import subprocess
import sys
import urllib.request
from pathlib import Path

from . import config as C
from .io_utils import now_iso, sha256, slurm_info, write_new_json

PKG = Path(__file__).resolve().parent


def _git(path, *args):
    try:
        return subprocess.check_output(["git", "-C", str(path), *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def code_fingerprint():
    files = sorted(list(PKG.rglob("*.py")) + list((PKG.parent / "scripts").rglob("*.py")) +
                   list((PKG.parent / "slurm").rglob("*")))
    per = {str(f.relative_to(PKG.parent)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files if f.is_file()}
    return {"files": per, "combined": sha256(json.dumps(per, sort_keys=True))}


def vllm_info(base_url: str):
    root = base_url.rsplit("/v1", 1)[0]
    out = {"base_url": base_url}
    for ep in ("version", "v1/models"):
        try:
            with urllib.request.urlopen(f"{root}/{ep}", timeout=10) as r:
                out[ep] = json.loads(r.read().decode())
        except Exception as ex:
            out[ep] = f"unavailable: {ex}"
    return out


def model_generation_config(repo: str, rev: str):
    p = C.D / "hf_cache/hub" / f"models--{repo.replace('/', '--')}" / "snapshots" / rev / "generation_config.json"
    return json.loads(p.read_text()) if p.exists() else f"missing: {p}"


def prompt_hashes():
    sys.path.insert(0, str(C.AGENT_DIR))
    from dr_agent.shared_prompts import UNIFIED_TOOL_CALLING_STRUCTURED_PROMPTS
    from workflows.auto_search_sft import WebPageReaderAgentV2
    P = UNIFIED_TOOL_CALLING_STRUCTURED_PROMPTS["v20250907"]
    items = {"search_system_prompt": P["system_prompt"],
             "additional_instructions.short_form": P["additional_instructions"]["short_form"],
             "answer_agent_followup": "Now please generate an answer based on the search results by far.",
             "browse_reader_prompt": WebPageReaderAgentV2.prompt}
    try:
        from .scoring import prompts as SP
        items.update({f"judge.{k}": v for k, v in SP.ALL.items()})
    except Exception:
        pass
    return {k: {"sha256": sha256(v), "text": v} for k, v in items.items()}


def write_manifest(batch: str, extra: dict = None) -> Path:
    git_info = {}
    gi = PKG.parent / "GIT_INFO.json"
    if gi.exists():
        git_info = json.loads(gi.read_text())
    m = {
        "batch": batch, "created": now_iso(), "slurm": slurm_info(),
        "causaltrace_git": git_info, "causaltrace_code_fingerprint": code_fingerprint(),
        "dr_tulu_git": {"commit": _git(C.AGENT_DIR, "rev-parse", "HEAD"),
                        "status_tracked_changes": _git(C.AGENT_DIR, "status", "--short", "--untracked-files=no")},
        "python": sys.version, "platform": platform.platform(),
        "packages": {},
        "servers": {"search_agent_vllm": [vllm_info(u) for u in C.SEARCH_BASE_URLS], "browse_agent_vllm": vllm_info(C.BROWSE_BASE_URL),
                    "vllm_serve_args": {"dtype": "auto", "max_model_len": 40960, "gpu_memory_utilization": 0.90,
                                        "generation_config": "auto (model's generation_config.json)"},
                    "mcp_port": C.MCP_PORT, "mcp_flags": "--no-cache (harness-level cache only)"},
        "model_generation_configs": {
            C.AGENT["search_agent_model_name"]: model_generation_config(C.AGENT["search_agent_model_name"],
                                                                        C.AGENT["search_agent_model_revision"]),
            C.AGENT["browse_agent_model_name"]: model_generation_config(C.AGENT["browse_agent_model_name"],
                                                                        C.AGENT["browse_agent_model_revision"])},
        "config": C.as_dict(),
        "prompts": prompt_hashes(),
        "decisions_log": [
            "2026-11-30: judge gpt-4.1-mini -> gemini-3.8-flash (user); prompts/batching/parsing unchanged",
            "2026-12-01: pilot extended from K=4 to K=8 per arm (keep/delete/sham) after K=4 pilot showed low per-site "
            "power (min two-sided perm p ~0.03); runs 5..8 added with the same seeding rule, runs 1..4 untouched; "
            "K=8 labels written under pairs tag pairs_v1_k8 (K=4 labels pairs_v1 kept)",
            "2026-12-01: full run scaled to the judge budget (user: ~$150): all 290 non-pilot queries, K=6 per arm "
            "(keep/delete), no sham (spec: pilot only), site caps unchanged (3 steps x 3 sources, max 8/query). "
            "Generation GPUs: A6000 or L40S (both 48GB; same vLLM args), whichever Slurm allocates first",
            "2026-12-01: judge transport for the full run = Gemini Developer API (user's own key, GEMINI_API_KEY) in "
            "Batch Mode (50% price; JSONL file upload). Same model gemini-3.8-flash, same request content "
            "(one user message, temperature 0, JSON mode for claims), same retry/skip semantics (a retry = the request "
            "re-sent in a later batch). Equivalence vs the online pilot judge checked on pilot runs under a separate tag",
            "2026-12-04: PHASE 2 starts (docs/PHASE2.md): explainer (Qwen3-4B-Base+LoRA; targets T1 inverse-variance "
            "weighted, T2, influential; 5-fold survey-grouped CV) and step-level DPO on DR-Tulu-8B (reward = predicted "
            "T1 or T2 per the explainer gate; sources new to the prefix and not survey-flagged; similarity and random "
            "pair controls); evaluation on ResearchQA test_mini (776, untouched) with the phase 1 rubric judge "
            "(unchanged) + local NLI citation grounding. New code paths are opt-in (CT_RUNS_DIR, --queries-file "
            "--base-only, CT_S2_RATE=0.85 vs 0.5 in phase 1, CT_TULU_MODEL); phase 1 defaults unchanged",
            "2026-12-04: explainer gate (5-fold survey-grouped CV, query-clustered bootstrap): influential AUROC 0.676 vs "
            "similarity 0.545 (diff +0.131, CI [0.086, 0.175]) -> pass; T1 Spearman 0.028 (CI includes 0) -> fail; DPO "
            "reward = predicted T2. Serper main key exhausted 15:35-15:50 UTC; switched to the user's backup key "
            "(env.sh sources secrets/serper_backup.env last); credit errors are transient (retried, never cached/shown)",
            "2026-12-04: DPO pairs count-matched (same tool AND same number of eligible sources) before any training: "
            "with V a sum, unmatched pairs mostly preferred returning more sources (partial data: 98.6% of similarity "
            "pairs, 66% of pred_T2 pairs). Candidate scoring reuses the prefix KV cache (checked vs full forward: "
            "max diff 0.07 z, bf16 noise)",
            "2026-12-03: bug fix in query-lock stale detection (squeue 'Invalid job id' for a purged job was treated as "
            "'still running', so 23 queries left mid-way by 3 shard jobs that hit their 24 h limit were never taken over); "
            "fixed and finished by cleanup helper jobs + a fresh judge job (same code path, resumable: only missing runs ran)",
            "2026-12-02: generation speed-up only (no method change): query locks (data/locks/q) + helper jobs that take "
            "the not-yet-started shards' queries from the back; GPUs widened to any 48/80/96GB type on preempt "
            "(same model revisions, same vLLM args); tool rate limits split over up to 8 concurrent jobs. "
            "Later the same day the 4 original shard processes were restarted in place (same job, servers, env) with "
            "the lock-aware code (in-flight runs re-run from scratch; no attempt is lost or double-counted) and "
            "steal-all helpers added, so every job shares the remaining queries",
            "2026-11-30: judge access via Vertex AI (project <gcp-project>, location global, ADC; us-central1 returns 404 for this model) instead of the "
            "AI Studio key (free tier); same model, same request content",
            "2026-11-30: v1 metrics = T1,T2,T4,T5,T7 only (user); raw data kept for T3/T6",
            "2026-11-30: Business & Economics dropped (only 5 non-test_mini questions); 6 domains x 50",
            "2026-11-30: 4 fresh keep runs per edit step (base suffix not reused as keep #1)",
            "2026-11-30: K=4 per arm for pilot; revisit after sham calibration",
            "2026-11-30: tools = DR Tulu eval setup: snippet_search=S2 (no API key), google_search=Serper, "
            "browse_webpage=Jina+Qwen3-8B reader",
            "2026-11-30: MCP server run with --no-cache; harness file-per-key cache; transient tool errors retried "
            "and never cached (stock S2 wrapper turns 429 into 'No results found'; stock browse swallows Jina errors)",
            "2026-11-30: edit steps restricted to search steps with >=2 sources (spec 5.2) -> browsed pages are "
            "never edit targets, but deleted URLs are blocked in later browse calls (reader sees 'URL: ...' only)",
        ],
    }
    for pkg in ("vllm", "torch", "transformers", "litellm", "mcp", "fastmcp", "pydantic", "openai", "dr_agent"):
        try:
            from importlib.metadata import version
            m["packages"][pkg] = version(pkg.replace("_", "-"))
        except Exception as ex:
            m["packages"][pkg] = f"n/a ({ex})"
    if extra:
        m.update(extra)
    # exact code snapshot (the repo may have no commits yet): DATA/code_snapshots/<fingerprint>.tar.gz
    import tarfile
    snap = C.DATA / "code_snapshots" / f"{m['causaltrace_code_fingerprint']['combined'][:16]}.tar.gz"
    if not snap.exists():
        snap.parent.mkdir(parents=True, exist_ok=True)
        # unique tmp per process: concurrent jobs with the same code fingerprint must not share a tmp file
        tmp = snap.with_name(f"{snap.name}.{os.getpid()}_{uuid.uuid4().hex[:8]}.tmp")
        with tarfile.open(tmp, "w:gz") as tf:
            for sub in ("causaltrace", "scripts", "slurm", "tests"):
                if (PKG.parent / sub).exists():
                    tf.add(PKG.parent / sub, arcname=sub,
                           filter=lambda ti: None if "__pycache__" in ti.name else ti)
        if snap.exists():  # another process finished the identical snapshot first
            tmp.unlink(missing_ok=True)
        else:
            os.replace(tmp, snap)
    m["code_snapshot"] = str(snap)
    stem = f"{batch}__{m['created'].replace(':', '').replace('+', 'Z')[:17]}"
    for i in range(100):  # same batch name + same second in two processes -> suffix instead of crashing
        p = C.DATA / "manifests" / (f"{stem}.json" if i == 0 else f"{stem}_{i}.json")
        try:
            write_new_json(p, m)
            return p
        except FileExistsError:
            continue
    raise FileExistsError(f"manifest {stem}: 100 name collisions")
