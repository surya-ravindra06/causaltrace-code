# CausalTrace: Source-Deletion Experiment Spec

You are implementing the data-collection stage of a research project. Read this whole file before writing code. Where this spec says **VERIFY**, inspect the actual code or data first and do not assume.

---

## 0. One-paragraph summary

We run a deep research agent (DR Tulu-8B) on open-ended research questions from ResearchQA. For each question we record one full "base" trajectory. We then pick about 8 sources (search results the agent saw) and, for each one, ask: *how much did this source matter?* We answer by re-running the agent from the exact point where the source appeared, once with the source left in ("keep") and once with it removed ("delete"), 4 times each, and comparing the resulting reports with 7 metrics (T1 to T7). The output is one labeled row per source. These rows will later train an "explainer" model that predicts a source's importance from the trajectory prefix alone. **The current goal is only to run this experiment and save everything cleanly and reproducibly.**

---

## 1. Concepts you must get right

| Term | Meaning |
|---|---|
| **Trajectory** | The agent's full run: question, then a sequence of steps (thinking, a tool call, the tool's output), ending in a final long-form answer with citations. |
| **Step t** | One tool call and its output. Steps are numbered 1, 2, 3, ... in order. |
| **Source** | One item inside a tool output: one search snippet (web search), one paper snippet (paper search), or one browsed page. A single search step usually returns several sources. |
| **Site** | A (query, step t, source d) triple that we test. |
| **Prefix at step t** | Everything the agent has seen up to and including the tool output of step t. This must be byte-identical across all continuations for that step. |
| **Continuation** | Starting from a prefix, letting the agent generate everything after it (more steps and the final report). |
| **Keep run (arm A)** | Continuation from the unchanged prefix at step t. Measures natural randomness. |
| **Delete run (arm B)** | Continuation from the prefix at step t with source d removed from that tool output, and d blocked from all later tool outputs in that run. |

### The run structure (this is the core of the experiment)

```
Base run (ONCE per query):
  q -> s1 -> s2 -> s3[d1 d2 d3 d4] -> s4 -> s5 -> report

At an edit step (here s3), branch off and regenerate the rest:

KEEP   (nothing removed):  q -> s1 -> s2 -> s3[d1 d2 d3 d4] -> ... -> report   x4
                           (= the base run's own ending + 3 NEW continuations)
DELETE (d2 removed):       q -> s1 -> s2 -> s3[d1    d3 d4] -> ... -> report   x4
```

- The base trajectory is run **once**. Keep runs are **not** fresh full runs: they branch off the base run at step t, so their prefix is identical to the delete runs' prefix.
- The base run's suffix after step t counts as keep run #1. Generate 3 more.
- All sources at the same edit step **share** the same 4 keep runs.
- Each source gets its own 4 delete runs.
- Why repeat 4 times: the agent samples at temperature > 0, so two continuations from the same prefix differ even with nothing removed. The keep runs measure that noise; only the difference beyond it is attributed to deleting the source.

---

## 2. Agent setup (DR Tulu)

Repo: `https://github.com/rlresearch/dr-tulu` (agent library in `agent/`, package `dr_agent`).

| Item | Setting |
|---|---|
| Agent model | `rl-research/DR-Tulu-8B` via vLLM, GPU 0, `--max-model-len 40960` |
| Browse helper | `Qwen/Qwen3-8B` via vLLM, GPU 1 (the official eval runs both servers on one node) |
| Tool backend | MCP server: `python -m dr_agent.mcp_backend.main --port 8000` (supports `MCP_CACHE_DIR`) |
| Agent loop | `agent/workflows/auto_search_sft.py` with `workflows/auto_search_sft.yaml` and overrides `use_browse_agent=true,search_agent_max_tool_calls=10,browse_tool_name=jina` (the settings used in the repo's README evaluation loop) |
| Dataset name | Use the workflow's built-in `research_qa` dataset setting so the system prompt and dataset-specific instructions match DR Tulu's own ResearchQA evaluation. **VERIFY** the exact name in the workflow code. |
| API keys | `SERPER_API_KEY`, `S2_API_KEY`, `JINA_API_KEY` |
| Decoding | Use the workflow's default decoding for `research_qa` unchanged (the yaml sets `search_agent_temperature: 1.0`, `search_agent_max_tokens: 16000`). **Do not change decoding between arms.** Record temperature, top_p, max_tokens, and a per-sample seed. |

**VERIFY before writing the resume logic:**
1. How the loop builds context. The DR Tulu paper describes a single growing context: the model emits `<call_tool name="...">query</call_tool>`, the tool output is appended as plain text, and the final answer is in `<answer>...</answer>`. Confirm this in the code.
2. Exact tool names (likely `google_search`, `snippet_search` or `paper_search`, and `browse_webpage` or `web_browse`).
3. The exact text format of each tool's output, including how each snippet is delimited and identified (the SFT data shows `<snippet id="S_xxx">` blocks, with citations as `<cite id=...>` in the answer).
4. What a failed page fetch looks like in tool output (we reuse this format; see 3.3).

---

## 3. Infrastructure to build

### 3.1 Tool cache and replay (determinism)

Live search changes over time, and the browse helper is itself a sampled LLM. Both would add noise unrelated to our edit.

- Cache **every** tool call, keyed by `(tool_name, normalized_args)`. Normalize by lowercasing, trimming whitespace and sorting args.
- Cache the **final text the agent sees**, including the Qwen3-8B browse summary. Key browse calls by `(url, browse_query)` so the keep and delete arms see the same summary for the same page.
- On a cache hit, return the stored output. On a miss, call the live tool once, store it, and log `cache_miss=true`.
- The base run fills the cache. Continuations reuse it. New queries issued during continuations miss once and are then cached.
- **Same-session rule:** run all continuations for one query (both arms) close together in time, so any live drift affects both arms equally.

### 3.2 Resume from a prefix

Implement `resume(prefix_state, seed, edit=None) -> continuation`:
- `prefix_state` is the exact agent state right after the tool output of step t. Store it as the raw context string (and token IDs if the loop exposes them).
- Continue the normal agent loop from there, using dr-agent-lib's own tool execution and output formatting so the format is identical to a normal run.
- If `edit` is given, it is applied to the step-t tool output before resuming (3.3), and a block filter is installed for all later tool outputs.
- Respect the same max-tool-call budget as the base run, counting the steps already in the prefix.

### 3.3 The deletion edit

For a site (t, d):
1. **At step t:** remove d's block from the tool output text. Leave all other blocks byte-identical, including their IDs. **Do not renumber.**
2. **Later steps (blocking):** in every later tool output of that continuation, remove any result that matches d by any of: same canonical URL, same Semantic Scholar paper/corpus ID, or same normalized text hash.
3. **If the agent later tries to browse d's URL:** return the same failure message the tool returns for an unreachable page (VERIFY its format).
4. **If d is itself a browsed page** (the whole output of a browse step): replace that step's output with the failure message.
5. Select only sources whose **first appearance** is at step t, so the edit is made where the agent first saw it.

### 3.4 Canonical source identity

Give every source a stable `source_id`:
- Web results: canonical URL (lowercase host, drop fragments and tracking params).
- Paper results: Semantic Scholar paper/corpus ID if present, else URL.
- Also store `text_hash` = sha1 of whitespace-normalized text.

Use `source_id` and `text_hash` for blocking (3.3) and for T5.

### 3.5 Sham edit (negative control)

`edit=sham`: run through the exact edit code path but remove nothing. Used only in the pilot (section 8).

---

## 4. Dataset: ResearchQA

- Source: Hugging Face `realliyifei/ResearchQA`; scripts at `https://github.com/realliyifei/ResearchQA` (`download_researchqa.py`, `compute_coverage.py`).
- Splits: full ~21.4K, test 3,750, valid 703, test_mini 776.
- Each question has its own rubric of about 7.5 items. Items are yes/no style criteria of three kinds: information, depth, citation. They are scored for coverage by gpt-4.1-mini through `compute_coverage.py`.
- **VERIFY** the field names for question text, rubric items, research field and top-level domain (7 domains, 75 fields). Do not hardcode domain names; read them from the data.

### Sampling and split
1. **Exclude test_mini** from the pool. It stays untouched for later evaluation.
2. Sample `N_PER_DOMAIN` questions from each of the 7 domains (default 43, so about 300 in total; make it a config value).
3. Within each domain, split 80/20 into `train` and `test` with a fixed seed. If cheap, keep questions from the same source survey on the same side.
4. Save `queries.jsonl` with: `query_id, domain, field, question, rubric (list of items), split, source_survey (if available)`.

---

## 5. Site selection (per query)

After the base run:
1. **Skip the query** if the base run has fewer than 3 tool calls, hit the context limit, or produced no final answer. Log the reason.
2. **Edit steps:** choose up to 3 steps (early, middle, late) among steps whose output has at least 2 sources.
3. **Sources per step:** up to 3 per step, about 8 per query in total. Choose:
   - one source cited in the base report, if any;
   - one uncited source;
   - one at random among the rest.
   - Only sources whose first appearance is this step (3.3).
4. Save each site with: `site_id, query_id, step, source_id, source_type (web/paper/page), rank_in_step, text, url, cited_in_base (bool), selection_reason`.

---

## 6. Runs to generate (per query)

| Run | Count | From |
|---|---|---|
| Base | 1 | the question |
| Keep (new) | 3 per edit step, so ≤ 9 | prefix at step t, unchanged |
| Delete | 4 per site, so ≤ 32 | prefix at step t, d removed |
| **Total** | **≤ 42** | |

- Seeds: give each continuation a unique, recorded seed. Never reuse a seed across arms.
- **Failures:** if a continuation errors, retry up to 2 times with a new seed. If it still fails (no answer, context overflow, or tool-budget exhaustion with no answer), mark it `valid=false`.
- **Site validity:** a site needs ≥ 3 valid keep and ≥ 3 valid delete runs. Otherwise mark it `valid=false` and keep the raw data anyway.

---

## 7. Metrics (computed for every site)

**Notation:** A = the keep runs at step t (A1..A4), B = the delete runs for source d (B1..B4).
- Score metrics: `mean(A) − mean(B)`, or the reverse where stated.
- Distance metrics subtract a noise floor: `mean over A×B pairs − mean over A×A pairs`.
- Store every raw per-run value and per-pair value, not only the final number, so everything can be recomputed.

### T1: Δrubric score (gold, report quality)
- Score every final report against its question's ResearchQA rubric using the **official** `compute_coverage.py` (gpt-4.1-mini).
- DR Tulu's `scripts/evaluate.py research_qa` may wrap the same scoring. **VERIFY** and use exactly one scorer for everything.
- Store per-item scores and the report's overall coverage score.
- Strip DR Tulu's citation/snippet markup to plain text first, **only if** the official ResearchQA evaluation does so. **VERIFY** how DR Tulu's eval converts its output.
- `T1 = mean(coverage over A) − mean(coverage over B)`. Positive means the source helped.

### T2: Content drift (no gold needed)
1. **Claim extraction** (once per report): gpt-4.1-mini, temperature 0, JSON output. Prompt adapted from FActScore-style atomic fact decomposition:
   > "Break the following answer into a list of atomic factual claims. Each claim must be a single, self-contained statement that can be checked on its own. Resolve pronouns. Do not include opinions, hedges or meta-statements about the answer. Return JSON: {"claims": [...]}. Answer: {report_text}"
2. **Claim matching** between reports X and Y: claim c in X is *matched* in Y if some claim in Y entails c.
   - Local NLI model `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`.
   - Threshold: entailment probability ≥ 0.5.
   - To save compute, compare c only against its top-5 most similar claims in Y by embedding (Qwen3-Embedding-0.6B).
3. **Pair score:**
   - P = matched(X→Y)/|X|, R = matched(Y→X)/|Y|.
   - F1 = 2PR/(P+R); drift = 1 − F1.
   - If both reports have 0 claims, drift = 0; if exactly one does, drift = 1.
4. `T2 = mean drift over the 16 A×B pairs − mean drift over the 6 A×A pairs`.

### T3: Source-carried claims
1. For each keep report A_i: one batched gpt-4.1-mini call with the source d's text and A_i's claim list. It returns, for each claim, whether d supports it:
   > "Here is a source text and a numbered list of claims. For each claim, answer 1 if the source text directly supports the claim, else 0. Return JSON: {"supported": [0/1, ...]}."
   - Call the supported set S_i.
2. For an ordered pair (A_i, Y): `lost(A_i, Y) = |{c in S_i : c not matched in Y}| / |claims(A_i)|`, using the T2 matching.
3. `T3 = mean over (A_i, B_j) [16 pairs] − mean over (A_i, A_k), i≠k [12 ordered pairs]`.

### T4: Next-query shift (deterministic)
- For each continuation, take the first query issued after step t.
- Embed it with `Qwen/Qwen3-Embedding-0.6B`; d = 1 − cosine similarity.
- Edge cases: if one run issues a query and the other answers immediately, d = 1. If both answer immediately, d = 0.
- `T4 = mean over A×B − mean over A×A`.

### T5: Retrieval divergence (deterministic)
- For each continuation, take the set of `source_id`s retrieved in all tool outputs after step t, **excluding d**.
- Jaccard distance = 1 − |X∩Y| / |X∪Y|. If both sets are empty, distance = 0.
- `T5 = mean over A×B − mean over A×A`.

### T6: Δcitation accuracy (LLM judge)
1. Parse (statement, cited snippet IDs) pairs from the final answer's citation tags. This is deterministic.
2. Look up each cited snippet's **cached** text: exactly what the agent saw, no refetching.
3. Judge support in one batched gpt-4.1-mini call per report, adapting the FACT support prompt from the DeepResearch Bench repo (`https://github.com/Ayanami0730/deep_research_bench`); VERIFY its wording there. Output: supported (1) or not (0) per pair.
4. Per-report citation accuracy = supported / total. A report with 0 citations gets NaN, and its citation count is stored.
5. `T6 = nanmean(A) − nanmean(B)`.
6. Hand-check about 50 judged pairs once, to confirm the gpt-4.1-mini swap is reasonable.

### T7: Δtool calls
- Count tool calls after step t in each continuation.
- `T7 = mean(B) − mean(A)`. Positive means the agent searched more to compensate.

### Significance and the "influential" label
- **T1:** exact permutation test. Pool the 8 per-run scores and enumerate all C(8,4) = 70 splits. p = share of splits with |mean difference| ≥ the observed one.
- **T2:** the same, recomputing the T2 statistic from stored pairwise drifts under each relabeling.
- `influential = (p_T1 < 0.05) or (p_T2 < 0.05)`.
- With 8 runs the smallest possible p is 2/70 ≈ 0.029, so 0.05 is attainable.
- Also store the p-values for T3 to T7 the same way, for analysis.

### Extra per-site fields (recorded, not targets)
- `cited_in_base`, `rank_in_step`, `step`, `source_type`, `n_valid_A`, `n_valid_B`, all raw per-run and per-pair values.
- **Probe (cheap, optional but recommended):** with vLLM `prompt_logprobs`, the summed log-probability of the base run's actual next action (text up to the next `</call_tool>` or `</answer>`), given the prefix with d versus without d. Store both values and the difference.

---

## 8. Pilot first (10 queries), then scale

1. **Replay check:** with greedy decoding, resume an unedited base run at step t. The tool-call sequence must match the base run exactly.
2. **Sham check:** for each pilot site, also run 4 sham continuations, and compute T1/T2 as if sham were B. Sham should be significant on ≤ 10% of sites.
3. **Signal check:** deleting a cited source should be significant on ≥ 30% of such sites.
4. **Blocking check:** a deleted source never appears in any later tool output of a delete run.
5. **Cost sheet:** tokens and wall time per continuation, cache-miss rate, and judge tokens per report.
6. **If the sham check fails:** raise K to 6 per arm, or lower the temperature. Change one thing at a time and record the decision in the manifest.

Only after the pilot passes, run the full query set.

---

## 9. Storage layout (everything resumable and idempotent)

```
data/
  manifest.json            # model IDs, vLLM version, decoding params, prompts + their hashes, NLI/embedding model IDs, judge model, git commits, dates
  queries.jsonl            # section 4
  cache/                   # tool cache (section 3.1)
  runs/{query_id}/
    base.json              # full trajectory (schema below)
    sites.jsonl            # section 5
    cont/{cont_id}.json    # every keep / delete / sham continuation
  scores/
    rubric/{run_id}.json   # per-item + overall coverage, raw judge output
    claims/{run_id}.json   # extracted claims, raw judge output
    support/{site_id}_{run_id}.json   # T3 support flags
    citations/{run_id}.json           # T6 pairs + judgments
    pairs/{site_id}.json   # all pairwise distances for T2, T3, T4, T5
  labels/
    sites.parquet          # ONE ROW PER SITE: T1..T7, cross terms, noise floors, p-values, influential, validity, metadata, split
```

**Trajectory JSON (base and continuations):**
```
run_id, query_id, arm (base|keep|delete|sham), site_id (null for base/keep), edit_step,
parent_run_id, seed, decoding{...}, prefix_hash,
prefix_text (base: null; continuations: stored once per (query, step) and referenced by hash),
steps: [ {step, thought_text, tool_name, tool_args, tool_output_text,
          sources: [{source_id, text_hash, type, url, paper_id, title, text, rank, snippet_id}],
          cache_hit, timestamp} ],
final_answer_text, citations: [{statement, snippet_ids}],
n_tool_calls_total, n_tool_calls_after_t, tokens_in, tokens_out, wall_seconds,
valid, failure_reason
```

**Rules:**
- Every job checks whether its output file exists and skips it if so, so the pipeline can be rerun after crashes.
- Store raw judge responses alongside parsed values.
- Never overwrite: new prompt or model versions write new files tagged with a version.

---

## 10. What the explainer will later need (so save it now)

For each site, the explainer's input is: the question, the prefix up to and including step t's tool output (so d is in context), and d's text. Its outputs are T1 to T7 plus `influential`. Make sure `labels/sites.parquet` can be joined to the stored prefix text and source text by `query_id`, `edit_step` and `site_id`, and carries the `split` column from `queries.jsonl`.

---

## 11. Rough scale (to sanity-check your plan)

| Item | Approximate |
|---|---|
| Queries | ~300 (7 domains × 43) |
| Sites | ~2,400 |
| Agent rollouts | ~12,600 (mostly suffixes, not full runs) |
| Judge calls | per report: 1 rubric scoring + 1 claim extraction + 1 citation batch; plus 1 support batch per (site, keep report) |
| GPUs | 2× A6000: DR Tulu on one, browse helper (and the NLI/embedding models when idle) on the other |

Use high concurrency against vLLM (async requests) and parallel judge calls with rate-limit backoff.

---

## 12. Checklist before you start coding

- [ ] Read `dr_agent` and confirm the context format, tool names, tool output format, citation format and the failure message (section 2).
- [ ] Confirm the ResearchQA field names and how DR Tulu's eval converts output before scoring (sections 4 and 7).
- [ ] Implement cache/replay, resume, edit/blocking, sham (section 3) and unit-test each.
- [ ] Run the pilot (section 8) and write a short report before scaling.