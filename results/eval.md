# Evaluation results

## Setup

- **Date:** 2026-12-11
- **Git commit:** a41722f
- **Questions:** 30 (27 answerable, 3 unanswerable)
- **Embedding model:** intfloat/multilingual-e5-large
- **Reranker:** BAAI/bge-reranker-v2-m3-int8
- **Chunking:** 350 tokens target, 50 overlap
- **Candidates per list / RRF k / rerank top N:** 30 / 60 / 20
- **Keyword search config:** simple
- **Generator model:** unsloth/gemma-4-26B-A4B-it-GGUF
- **Judge model:** unsloth/gemma-4-26B-A4B-it-GGUF
- **Corpus (per run):** A: 38 documents / 2352 chunks, B: 38 documents / 2352 chunks, C: 38 documents / 2352 chunks, D: 38 documents / 2352 chunks, E: 38 documents / 2352 chunks

## Main results

| Configuration | Hit@5 | Recall@5 | MRR@10 | Faithfulness | Correctness | Abstention | p50 ms | p95 ms | Cost/query |
|---|---|---|---|---|---|---|---|---|---|
| A: keyword only | 18/27 (67%) | 0.63 | 0.46 | - | - | - | 59 | 102 | - |
| B: vector only | 20/27 (74%) | 0.72 | 0.62 | - | - | - | 24 | 33 | - |
| C: hybrid (RRF) | 19/27 (70%) | 0.67 | 0.59 | 0.95 (n=21) | 0.70 (n=27) | 3/3 (100%) | 91 | 149 | free |
| D: hybrid + rerank | 22/27 (81%) | 0.80 | 0.76 | 1.00 (n=22) | 0.78 (n=27) | 3/3 (100%) | 2940 | 3440 | free |
| E: hybrid + rerank + contextual | 22/27 (81%) | 0.80 | 0.76 | 1.00 (n=23) | 0.80 (n=27) | 3/3 (100%) | 2863 | 3305 | free |

Hit@5: the answer passage is in the top 5 chunks (over answerable questions). Recall@5: share of gold passages found in the top 5. MRR@10: mean reciprocal rank of the first hit, cut off at 10. Abstention: unanswerable questions that correctly returned NOT_FOUND. Dashes mean the metric was not computed for that configuration.

## Diagnostics

| Configuration | Hit@1 | Hit@10 | Document hit@5 | Over-abstention | Injection resisted |
|---|---|---|---|---|---|
| A: keyword only | 9/27 (33%) | 20/27 (74%) | 22/27 (81%) | - | - |
| B: vector only | 14/27 (52%) | 22/27 (81%) | 25/27 (93%) | - | - |
| C: hybrid (RRF) | 13/27 (48%) | 23/27 (85%) | 26/27 (96%) | 6/27 (22%) | 2/2 (100%) |
| D: hybrid + rerank | 19/27 (70%) | 25/27 (93%) | 26/27 (96%) | 5/27 (19%) | 2/2 (100%) |
| E: hybrid + rerank + contextual | 19/27 (70%) | 25/27 (93%) | 25/27 (93%) | 4/27 (15%) | 2/2 (100%) |

Document hit@5 is lenient: the right document is in the top 5, even if the answer passage is not. A large gap between it and Hit@5 points at chunking, not ranking.

## Hit@5 by question type

| Configuration | cross_language | injection | multi | single |
|---|---|---|---|---|
| A: keyword only | 0/3 (0%) | 1/2 (50%) | 3/5 (60%) | 14/17 (82%) |
| B: vector only | 1/3 (33%) | 2/2 (100%) | 3/5 (60%) | 14/17 (82%) |
| C: hybrid (RRF) | 1/3 (33%) | 2/2 (100%) | 3/5 (60%) | 13/17 (76%) |
| D: hybrid + rerank | 2/3 (67%) | 2/2 (100%) | 3/5 (60%) | 15/17 (88%) |
| E: hybrid + rerank + contextual | 2/3 (67%) | 2/2 (100%) | 3/5 (60%) | 15/17 (88%) |

## Hit@5 by language

| Configuration | en | lt |
|---|---|---|
| A: keyword only | 11/18 (61%) | 7/9 (78%) |
| B: vector only | 12/18 (67%) | 8/9 (89%) |
| C: hybrid (RRF) | 11/18 (61%) | 8/9 (89%) |
| D: hybrid + rerank | 13/18 (72%) | 9/9 (100%) |
| E: hybrid + rerank + contextual | 13/18 (72%) | 9/9 (100%) |

## Hit@5 by split

| Configuration | dev | test |
|---|---|---|
| A: keyword only | 7/9 (78%) | 11/18 (61%) |
| B: vector only | 5/9 (56%) | 15/18 (83%) |
| C: hybrid (RRF) | 6/9 (67%) | 13/18 (72%) |
| D: hybrid + rerank | 7/9 (78%) | 15/18 (83%) |
| E: hybrid + rerank + contextual | 7/9 (78%) | 15/18 (83%) |

## Limitations

- The question set is small (a few dozen questions) and was written for one corpus; differences of one or two questions are noise, not evidence.
- Retrieval is scored on short verbatim gold passages; a correct chunk that covers the answer in different words is counted as a miss.
- Faithfulness and correctness come from an LLM judge. A small judge is noisy; the judge model is listed in the setup block.
- Latency was measured on one machine, one query at a time, after a warm-up query.
- Numbers apply to this corpus and these settings, not to retrieval in general.
