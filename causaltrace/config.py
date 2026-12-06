"""Single source of truth for every experiment setting. Everything here is dumped into manifest.json."""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
# P = project root holding causaltrace/ (this repo) and data/; D = the user data root two levels above it.
# Both default to the layout used for the paper ($D/projects/anlp/{causaltrace,data}); override with env vars.
P = Path(os.environ.get("P", Path(__file__).resolve().parents[2]))
D = Path(os.environ.get("D", P.parents[1]))
DATA = Path(os.environ.get("CT_DATA", P / "data"))  # experiment outputs root
RAW_RQA = P / "data/researchqa_raw"  # ResearchQA parquet files (full/test/valid/test_mini)
AGENT_DIR = Path(os.environ.get("DR_TULU_AGENT_DIR", D / "projects/dr_agents/dr-tulu/agent"))
TOOL_CACHE = DATA / "cache/tools"
# Phase 2 (explainer + DPO, 2026-12-04): base-only runs for new query sets / systems go to DATA/<CT_RUNS_DIR>/<qid>.
# Default "runs" = the deletion experiment. The tool cache stays shared (identical tool calls -> identical results).
RUNS_DIR = os.environ.get("CT_RUNS_DIR", "runs")
SYSTEM = dict(name=os.environ.get("CT_SYSTEM", "dr_tulu_released"),
              search_model_path=os.environ.get("CT_TULU_MODEL", "rl-research/DR-Tulu-8B"))

# ---------------------------------------------------------------- agent (DR Tulu eval setup)
AGENT = dict(
    workflow_yaml=str(AGENT_DIR / "workflows/auto_search_sft.yaml"),
    dataset_name="researchqa",  # VERIFIED: README's "research_qa" crashes the AnswerAgent; this selects short_form
    # google_search = Serper, snippet_search = Semantic Scholar snippets. CT_SEARCH_TOOL override is for
    # plumbing tests only (asserted to be unset when writing to the real data dir).
    search_tool_name=os.environ.get("CT_SEARCH_TOOL", "s2"),
    use_browse_agent=True,  # browse_webpage = Jina fetch -> Qwen3-8B WebPageReaderAgentV2
    browse_tool_name="jina",
    search_agent_max_tool_calls=10,
    search_agent_model_name="rl-research/DR-Tulu-8B",
    search_agent_model_revision="80181f15805fe8532efe24ec233717678fd66588",
    browse_agent_model_name="Qwen/Qwen3-8B",
    browse_agent_model_revision="b968826d9c46dd6066d109eabc6255188de91218",
    tokenizer_name="Qwen/Qwen3-8B",
)
# Decoding: the workflow's own defaults, unchanged between arms (yaml: temperature 1.0, max_tokens 32000).
# top_p=1.0 is sent by the client; top_k is NOT sent (client only sends it when != 1) so vLLM falls back to
# the model's generation_config.json (top_k=20). We record both "sent" and "server default" in the manifest.
DECODING = dict(temperature=1.0, top_p=1.0, max_tokens_total_context=32000, top_k_sent=None,
                browse_agent_temperature=0.3, browse_agent_max_tokens=32000)

# ---------------------------------------------------------------- servers (overridable per SLURM job)
SEARCH_BASE_URLS = os.environ.get("CT_SEARCH_URL", "http://localhost:30001/v1").split(",")
SEARCH_BASE_URL = SEARCH_BASE_URLS[0]
BROWSE_BASE_URL = os.environ.get("CT_BROWSE_URL", "http://localhost:30002/v1")
MCP_PORT = int(os.environ.get("CT_MCP_PORT", "8000"))

# ---------------------------------------------------------------- dataset sampling (spec section 4)
SAMPLING = dict(
    seed=20261129,
    exclude_domains=["Business & Economics"],  # only 5 non-test_mini questions exist -> dropped (decision 2026-11-30)
    n_per_domain=50,  # 6 domains x 50 = 300
    test_frac=0.2,  # 80/20 split within domain, grouped by source survey
    pilot_n=10,
)

# ---------------------------------------------------------------- site selection (spec section 5)
SITES = dict(min_base_tool_calls=3, max_edit_steps=3, max_sources_per_step=3, max_sites_per_query=8,
             min_sources_in_step=2)

# ---------------------------------------------------------------- runs (spec section 6)
RUNS = dict(
    # K per arm. Pilot v1 = 4; pilot extended to 8 on 2026-12-01 (user) via CT_K=8 (runs 5..8 added, 1..4 untouched).
    k_keep=int(os.environ.get("CT_K", 4)),  # FRESH keep continuations per edit step (base suffix NOT reused as keep #1)
    k_delete=int(os.environ.get("CT_K", 4)),
    k_sham=int(os.environ.get("CT_K", 4)),  # pilot only
    max_attempts=3,  # 1 try + 2 retries with a new seed
    run_timeout_s=90 * 60,  # generation only (starts after a replica slot is acquired)
    min_valid_per_arm=3,
    # Labels only: use runs with index k <= CT_LABEL_MAX_K per arm (None = all). Lets K=4/5/6/... be analysed from
    # the same K=8 data without regenerating.
    label_max_k=int(os.environ["CT_LABEL_MAX_K"]) if os.environ.get("CT_LABEL_MAX_K") else None,
)

# ---------------------------------------------------------------- concurrency / rate limits (per job)
N_JOBS = int(os.environ.get("CT_N_JOBS", "1"))  # number of concurrently running generation jobs
GLOBAL_RATE = {  # requests per second, GLOBAL across all jobs; per-job = global / N_JOBS
    # s2: 0.5 for the deletion experiment; phase 2 runs set CT_S2_RATE=0.85 (key limit is 1 req/s, no bursts)
    "serper": 5.0, "s2": float(os.environ.get("CT_S2_RATE", "0.5")), "jina": 3.0, "gemini": 8.0,
}
# S2 keyed limit is a strict 1 req/s (bursts of 2 -> 429s, observed in pilot 2026-11-30): no burst for s2.
RATE_BURST = {"serper": 2, "s2": 1, "jina": 2, "gemini": 2}
CONCURRENCY = dict(runs_per_job=int(os.environ.get("CT_RUNS_PER_JOB", "24")),
                   queries_in_flight=int(os.environ.get("CT_QUERIES_IN_FLIGHT", "3")),
                   per_replica=int(os.environ.get("CT_PER_REPLICA", "14")))  # ~KV capacity at ~13k-token contexts
TOOL_RETRY = dict(max_tries=14, base_delay=3.0, max_delay=90.0)

# ---------------------------------------------------------------- judge + scoring (v1: T1, T2, T4, T5, T7)
JUDGE = dict(
    # Access = Vertex AI on the course GCP project (credentials via Application Default Credentials; on Babel the
    # ADC file is $GOOGLE_APPLICATION_CREDENTIALS in $D/secrets). The request content is
    # unchanged; only the endpoint differs from the earlier AI Studio OpenAI-compatible setup.
    provider=os.environ.get("CT_JUDGE_PROVIDER", "vertex"),  # "vertex" | "gemini-api" | "gemini-batch" | "gemini-openai-compat"
    vertex_project=os.environ.get("CT_GCP_PROJECT", ""),
    vertex_location=os.environ.get("CT_GCP_LOCATION", "global"),  # gemini-3.8-flash is not served in us-central1 for this project (404); global works
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",  # only for provider=gemini-openai-compat
    model="gemini-3.8-flash",  # replaces gpt-4.1-mini (user decision 2026-11-30); everything else identical
    temperature=0,
    # Only the model is swapped. Request = exactly what the official call_gpt sends: one user message,
    # temperature=0, nothing else (no thinking/reasoning parameter -> model default). Claim extraction keeps the
    # spec's "temperature 0, JSON output".
    reasoning_effort=None,
    rubric_batch_size=8,  # official ResearchQA compute_coverage.py default
    rubric_count_mismatch_tries=3,  # official: retry(tries=3) on wrong number of lines, then skip the item
    # provider=gemini-batch only (transport; request content unchanged). Store = DATA/judge_batch/<batch_store>.
    batch_store=os.environ.get("CT_BATCH_STORE", "main"),
    batch_max_inflight_tokens=int(os.environ.get("CT_BATCH_MAX_INFLIGHT_TOKENS", "5000000")),  # start; adaptive
    batch_inflight_tokens_cap=int(os.environ.get("CT_BATCH_INFLIGHT_TOKENS_CAP", "200000000")),
    batch_max_requests=4000, batch_idle_s=int(os.environ.get("CT_BATCH_IDLE_S", "45")),
    batch_max_wait_s=int(os.environ.get("CT_BATCH_MAX_WAIT_S", "600")), batch_poll_s=30, batch_max_tries=6,
)
SCORING = dict(
    nli_model="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    nli_threshold=0.5,
    embed_model="Qwen/Qwen3-Embedding-0.6B",
    match_top_k=5,
    n_perm_alpha=0.05,
)
VERSION_TAGS = dict(rubric=os.environ.get("CT_RUBRIC_TAG", "rubric_v1_gemini38flash"),  # override only for checks
                    claims=os.environ.get("CT_CLAIMS_TAG", "claims_v1_gemini38flash"),
                    # CT_PAIRS_TAG=pairs_v1_nojudge -> partial labels (T4/T5/T7 only) before judge scores exist
                    pairs=os.environ.get("CT_PAIRS_TAG", "pairs_v1"))


def as_dict():
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in globals().items()
            if k.isupper() and not k.startswith("_")}
