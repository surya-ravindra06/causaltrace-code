# Pilot reports (phase 1)

Local copies of the pilot outputs (10 questions, 55 sites) that set the design of the full run. The story is in
[`docs/EXPERIMENTS.md` §3.3](../docs/EXPERIMENTS.md) and [`docs/HARNESS.md`](../docs/HARNESS.md) (status log).

| File | What |
|---|---|
| `pilot_report__2026-11-30T070226.*` | first pilot report after generation, before judging: run statuses, cache-miss rate, blocking check (0 violations) |
| `pilot_report__2026-11-30T214348.*` | K = 4 per arm, full judge: sham 1.8% (pass), influential 10.9%, cited-source check 8.1% (fails ≥ 30%) |
| `pilot_report__2026-12-01T231112.*` | K = 8 per arm: influential 29.1%, cited-source check 32.4% (pass), sham 10.9% (marginal) |
| `sites__pilot__…parquet` | pilot labels behind those reports (same columns as the phase 1 labels, see `results/README.md`) |
| `completeness__K8*.json` | completeness gates before scoring/labelling the K = 8 extension |
| `pilot_partial_T4_T5_T7__2026-11-30.json`, `NOTE*.json` | partial labels and notes from the pilot day |

K = 6 (the first 6 of the K = 8 runs) was then chosen for the full run to fit the judge budget; its pilot labels are
in `results/phase1/labels/sites__pilot__…_pairs_v1_k6__…parquet`.
