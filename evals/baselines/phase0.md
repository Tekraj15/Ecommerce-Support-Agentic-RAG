# Phase 0 baseline record

Date: 2026-12-29 · Branch: `feat/conversation-layer`

## Status

No API keys were available while Phase 0 was built, so **no live quality baseline exists yet**.
Every number below comes from offline runs and checks plumbing only. The live baseline and the
D2 comparison (decision D2: 2–3 candidates per tier) need the keys listed in `.env.example`:

```bash
python -m rag.retrieval.index_sample_docs --create-index    # index data/kb into Pinecone (once)
python -m evals.run_d2 --check                              # which candidates can run
python -m evals.run_d2 --tier fast                          # router tier
python -m evals.run_d2 --tier strong --ragas                # generation tier (live RAG eval)
```

Provider packages for all candidates are installed (D2 option B), so each candidate now needs only its API key. That includes Claude, and DeepSeek in both modes (`deepseek-compat:` thinking off, `deepseek:` thinking on).

## Offline RAG run (plumbing check, not a quality score)

`python -m rag.evaluation.evaluate_rag --offline` on `rag/evaluation/data/ecommerce_golden_v2.jsonl`
(38 rows). It uses the production controller, retriever and augmenter, with an in-memory index of
`data/kb`, a hashing embedder and an extractive fake LLM that never calls tools.

| metric | value | reading |
|---|---|---|
| error_rate | 0.000 | the pipeline runs end to end on every row |
| source_hit_rate | 0.962 | the indexed KB is retrievable (lexical embedder) |
| mean_retries | **2.000** | **every query uses both self-correction retries**: see finding 1 |
| fact_recall / fact_exact | 0.394 / 0.364 | not meaningful: the fake LLM copies sentences |
| abstain_accuracy | 0.600 | not meaningful offline |
| tool_set_accuracy | 0.000 | expected: the fake LLM never calls tools |

## Router test set (offline)

158 cases: 66 converted from `rasa/data/nlu.yml` and 92 authored (knowledge, handoff,
out_of_scope, clarify, multi-intent, typos). The keyword router scores 0.975 accuracy, but **that is
not a floor**. Its rules were written while looking at these cases, so the number is inflated by
leakage. It serves only as a regression check for the harness.

## Findings to carry into later phases

1. **The confidence threshold always triggers retries** (defect #5). Confidence is the mean
   similarity score, and with the default `RAG_CONFIDENCE_THRESHOLD=0.6` every query in the offline
   run (and in the HTTP smoke test) took 2 extra retrieve-and-generate rounds. With live models,
   each round adds a HyDE call and a generation call. The live baseline should report this cost.
   The fix is the Phase 2 grader design; until then the threshold can be tuned with the env var.
2. **The router test set is too easy.** A keyword list gets 97.5% on it. Before the Phase 1 router
   gate, add at least 150 held-out cases written without looking at the router (independent
   paraphrases, messy real-style messages, longer multi-turn snippets) and judge the gate on those.
3. **The v1 golden set (`ecommerce.jsonl`) can't be answered from repo data.** Store hours, gift
   wrapping, order "#123" and tools such as `get_tracking_info` exist nowhere, so the harness
   defaults to v2. v1 is kept unchanged (apart from a JSON fix) for reference.
