# Benchmark: Drex vs LLM judges, selectors and rerankers

Cost, latency and accuracy of the Drex evaluators and selectors against LlamaIndex's own
`FaithfulnessEvaluator` and `LLMSingleSelector` running on a strong and a cheap LLM. Every number
comes from `benchmark/results/*.json`; the per-example records (id, label, prediction, score,
tokens, latency, feedback snippet, error) are in the `.jsonl` next to each one. The
[reranking](#reranking) results compare `NaceRerank` with LlamaIndex's cross-encoder and LLM
rerankers on BEIR.

The faithfulness and routing runs date from October 2026, when `drex-max-v1.1` was the packages' default model, so its rows
are the headline. `drex` (`drex-v2.0` pinned explicitly) is kept for comparison. Drex has since
retired both and answers them with `drex-max-v2`; the packages now default to `drex-latest`, which
has not been benchmarked here.

## Results

### Faithfulness, length-matched (headline)

HaluEval QA items whose right and hallucinated answers differ by at most one word (both at least
two words), 250 items, 500 examples (250 faithful, 250 unfaithful; accuracy = balanced accuracy).

| System | Model | n | Accuracy | ROC-AUC | $ / 1k | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| `drex-max-v1.1` (then the default) | drex-max-v1.1 | 500 | 93.8% | 0.994 | $0.0076 | 559 | 782 |
| `drex` | drex-v2.0 | 500 | 89.0% | 0.951 | $0.0115 | 481 | 751 |
| `llm-strong` | claude-sonnet-5-5 | 500 | 90.0% | n/a | $1.29 | 1256 | 2468 |
| `llm-cheap` | gpt-5.4-nano | 500 | 76.6% | n/a | $0.0712 | 860 | 1279 |
| `drex-max-v1.1-noquery` (reference) | drex-max-v1.1 | 500 | 89.8% | 0.952 | $0.0067 | 550 | 802 |
| `drex-noquery` (reference) | drex-v2.0 | 500 | 89.2% | 0.914 | $0.0097 | 479 | 828 |
| `length-rule` (reference) | none | 500 | 54.6% | n/a | $0 | n/a | n/a |

### Faithfulness, random HaluEval sample

250 items drawn at random, 500 examples. This set has an answer-length shortcut (below).

| System | Model | n | Accuracy | ROC-AUC | $ / 1k | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| `drex-max-v1.1` (then the default) | drex-max-v1.1 | 500 | 86.6% | 0.987 | $0.0075 | 552 | 823 |
| `drex` | drex-v2.0 | 500 | 82.0% | 0.922 | $0.0113 | 480 | 837 |
| `llm-strong` | claude-sonnet-5-5 | 500 | 85.2% | n/a | $1.42 | 1384 | 7921 |
| `llm-cheap` | gpt-5.4-nano | 500 | 67.8% | n/a | $0.0709 | 883 | 1363 |
| `drex-noquery` (reference) | drex-v2.0 | 500 | 83.4% | 0.808 | $0.0096 | 475 | 852 |
| `length-rule` (reference) | none | 500 | 93.6% | n/a | $0 | n/a | n/a |

### Routing

320 queries, four tools (below). Accuracy only; balanced accuracy and AUC are not defined here.

| System | Model | n | Accuracy | $ / 1k | p50 ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|
| `drex-max-v1.1` (then the default) | drex-max-v1.1 | 320 | 98.1% | $0.0064 | 495 | 755 |
| `drex` | drex-v2.0 | 320 | 97.2% | $0.0090 | 480 | 949 |
| `llm-strong` | claude-sonnet-5-5 | 320 | 97.8% | $1.69 | 1672 | 2784 |
| `llm-cheap` | gpt-5.4-nano | 320 | 95.9% | $0.1064 | 1214 | 1657 |

No request failed or returned an unusable answer (`n_errors` is 0 in every JSON); a failure would
count as a wrong answer. LLM judges give a YES/NO verdict, so AUC is n/a for them.

### Cost and latency

Cost ratios (measured $/1k):

| Task | Sonnet 5.5 vs `drex-max-v1.1` | gpt-5.4-nano vs `drex-max-v1.1` | `drex-v2.0` vs `drex-max-v1.1` |
|---|---:|---:|---:|
| Faithfulness, matched | 169x | 9.4x | 1.5x |
| Faithfulness, random | 189x | 9.4x | 1.5x |
| Routing | 264x | 16.6x | 1.4x |

Median latency: Sonnet 5.5 is 2.2x to 3.4x slower than `drex-max-v1.1`, gpt-5.4-nano 1.5x to
2.5x. `drex-max-v1.1` costs $0.03 per 1M input tokens and `drex-v2.0` $0.06, so `drex-v2.0` is
both the more expensive and the less accurate Drex model here.

### Significance

The 95% interval on 500 examples is about plus or minus 2.6 points at 90% accuracy (3.3 at 82%),
and on 320 at 97% about plus or minus 1.9. Every system saw the same examples, so differences are
also checked paired, example by example (bootstrap 95% interval of the difference, and McNemar's
exact test):

- Matched faithfulness: our `drex-max-v1.1` evaluator scores 3.8 points above LlamaIndex's
  evaluator on Sonnet 5.5 (93.8% vs 90.0%; paired interval +2.0 to +5.6; 20 examples only
  `drex-max-v1.1` got right, 1 only Sonnet; p < 0.0001). **That gap comes from the question:**
  our evaluator sends it and LlamaIndex's does not (see the caveats). Given the same inputs,
  `drex-max-v1.1-noquery` and Sonnet 5.5 are not separable (89.8% vs 90.0%; paired interval -1.6
  to +1.0). So the fair reading is "on par with Sonnet 5.5 on the same inputs, and 93.8% as the
  package is used".
- Random-sample faithfulness: `drex-max-v1.1` and Sonnet 5.5 are not separable (86.6% vs 85.2%;
  paired interval -1.0 to +3.8).
- Routing: not separable (98.1% vs 97.8%; 1 example differs, in `drex-max-v1.1`'s favour).
- Against gpt-5.4-nano, `drex-max-v1.1` is ahead by 17.2 points on matched faithfulness (paired
  interval +13.6 to +21.0) and 18.8 on the random sample; on routing it is 2.2 points ahead
  (+0.0 to +4.4, p = 0.09), at the edge of sampling error.
- `drex-max-v1.1` against `drex-v2.0`: +4.8 points on matched faithfulness (+2.8 to +6.8) and
  +4.6 on the random sample, at two thirds of the cost; routing is not separable. `drex-v2.0`
  and Sonnet 5.5 are not separable on any task.

## Reranking

`NaceRerank` (default model `drex-latest`, which Drex served as `drex-max-v2`; every response
said so) against the rerankers LlamaIndex documents, on three public BEIR retrieval sets. Run on
2026-12-19. Every number comes from `results/rerank-<dataset>-<system>.json`, the per-query
rankings, scores and relevance labels (ids only, no text) are in the gzipped `.jsonl.gz` next to
each, and the comparisons below are in `results/rerank-summary.json` (`python -m benchmark.rerank_report`).

**Setup.** For each dataset, 200 test queries with at least one relevant document, drawn with a
fixed seed (20261219). The first stage is BM25 (`rank_bm25.BM25Okapi`, default parameters) over
title + text with lowercase whitespace tokens; it returns the top 30 candidates, and **every system
reranks the same 30** and returns a full ranking of them. nDCG@10 (the headline, linear graded
gains as in BEIR), Recall@10 and MRR@10 are computed against all judged relevant documents,
including ones BM25 never retrieved, so no reranker can exceed the first stage's recall@30.
Latency is the wall time of one rerank call.

### SciFact (n = 200)

| System | Model | nDCG@10 | Recall@10 | MRR@10 | p50 ms | p95 ms | $ / 1k queries |
|---|---|---:|---:|---:|---:|---:|---:|
| `bm25` (no rerank) | none | 0.548 | 0.688 | 0.510 | n/a | n/a | $0 |
| `drex` | drex-latest (drex-max-v2) | 0.684 | 0.752 | 0.673 | 508 | 1,016 | $0.46 |
| `cross-encoder-minilm` | cross-encoder/ms-marco-MiniLM-L-6-v2 | 0.639 | 0.737 | 0.619 | 50 | 51 | $0 (local) |
| `bge-reranker-base` | BAAI/bge-reranker-base | 0.640 | 0.734 | 0.622 | 325 | 342 | $0 (local) |
| `bge-reranker-v2-m3` | BAAI/bge-reranker-v2-m3 | 0.658 | 0.747 | 0.637 | 980 | 1,023 | $0 (local) |
| `llm-cheap` | gpt-5.4-nano | 0.566 | 0.715 | 0.526 | 1,249 | 2,274 | $2.33 |
| `llm-strong` | claude-sonnet-5-5 | 0.698 | 0.757 | 0.689 | 2,134 | 3,295 | $38.32 |
| `llm-haiku` | claude-haiku-5-5 | 0.674 | 0.747 | 0.661 | 2,808 | 4,210 | $2.45 |

### FiQA-2018 (n = 200)

| System | Model | nDCG@10 | Recall@10 | MRR@10 | p50 ms | p95 ms | $ / 1k queries |
|---|---|---:|---:|---:|---:|---:|---:|
| `bm25` (no rerank) | none | 0.173 | 0.220 | 0.224 | n/a | n/a | $0 |
| `drex` | drex-latest (drex-max-v2) | 0.296 | 0.292 | 0.421 | 392 | 636 | $0.32 |
| `cross-encoder-minilm` | cross-encoder/ms-marco-MiniLM-L-6-v2 | 0.246 | 0.274 | 0.342 | 50 | 51 | $0 (local) |
| `bge-reranker-base` | BAAI/bge-reranker-base | 0.235 | 0.255 | 0.319 | 311 | 335 | $0 (local) |
| `bge-reranker-v2-m3` | BAAI/bge-reranker-v2-m3 | 0.265 | 0.286 | 0.370 | 976 | 1,005 | $0 (local) |
| `llm-cheap` | gpt-5.4-nano | 0.189 | 0.223 | 0.256 | 1,329 | 2,614 | $1.77 |
| `llm-strong` | claude-sonnet-5-5 | 0.295 | 0.298 | 0.412 | 1,487 | 2,521 | $23.66 |
| `llm-haiku` | claude-haiku-5-5 | 0.264 | 0.272 | 0.364 | 2,916 | 3,985 | $1.76 |

### NFCorpus (n = 200)

NFCorpus is an academic dataset; for research, not cited in product claims. Its authors license it
for academic use only (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)), so Nace's product
copy quotes SciFact and FiQA only.

| System | Model | nDCG@10 | Recall@10 | MRR@10 | p50 ms | p95 ms | $ / 1k queries |
|---|---|---:|---:|---:|---:|---:|---:|
| `bm25` (no rerank) | none | 0.244 | 0.117 | 0.451 | n/a | n/a | $0 |
| `drex` | drex-latest (drex-max-v2) | 0.296 | 0.133 | 0.543 | 533 | 844 | $0.47 |
| `cross-encoder-minilm` | cross-encoder/ms-marco-MiniLM-L-6-v2 | 0.280 | 0.125 | 0.538 | 50 | 52 | $0 (local) |
| `bge-reranker-base` | BAAI/bge-reranker-base | 0.266 | 0.120 | 0.515 | 329 | 344 | $0 (local) |
| `bge-reranker-v2-m3` | BAAI/bge-reranker-v2-m3 | 0.278 | 0.129 | 0.522 | 979 | 1,013 | $0 (local) |
| `llm-cheap` | gpt-5.4-nano | 0.233 | 0.113 | 0.424 | 1,326 | 2,379 | $2.38 |
| `llm-strong` | claude-sonnet-5-5 | 0.301 | 0.134 | 0.557 | 2,006 | 3,619 | $39.42 |
| `llm-haiku` | claude-haiku-5-5 | 0.292 | 0.131 | 0.557 | 2,758 | 4,453 | $2.39 |

No query failed in any cell (`n_errors` is 0 in every JSON); a failed query would keep BM25 order
and count in `n_errors`. "$0 (local)" means no API bill: the cross-encoders ran on this machine
(Apple M4 Max, PyTorch MPS), and the hardware is not priced. Drex used about 8,100 (FiQA) to
11,700 (NFCorpus) input tokens per query at $0.04 per 1M.

### Significance

Paired by query, Drex's nDCG@10 minus each other system's, with a bootstrap 95% interval
(10,000 resamples) and the number of queries each side wins (most queries tie: the same top 10
in a different order often scores the same, or no relevant document was retrieved at all).

| Drex minus | SciFact | FiQA-2018 | NFCorpus |
|---|---|---|---|
| `bm25` | +0.136 (+0.098 to +0.176) | +0.123 (+0.093 to +0.154) | +0.052 (+0.034 to +0.070) |
| `cross-encoder-minilm` | +0.045 (+0.018 to +0.072) | +0.050 (+0.032 to +0.069) | +0.016 (+0.004 to +0.030) |
| `bge-reranker-base` | +0.044 (+0.017 to +0.071) | +0.062 (+0.041 to +0.084) | +0.030 (+0.015 to +0.047) |
| `bge-reranker-v2-m3` | +0.026 (+0.001 to +0.052) | +0.031 (+0.015 to +0.048) | +0.019 (+0.005 to +0.032) |
| `llm-cheap` | +0.119 (+0.084 to +0.155) | +0.108 (+0.078 to +0.140) | +0.063 (+0.043 to +0.083) |
| `llm-strong` | -0.013 (-0.029 to +0.002) | +0.002 (-0.011 to +0.013) | -0.005 (-0.014 to +0.005) |
| `llm-haiku` | +0.010 (-0.013 to +0.035) | +0.033 (+0.014 to +0.053) | +0.004 (-0.007 to +0.015) |

- Drex is ahead of every cross-encoder on all three sets, and the intervals exclude zero. Against
  the strongest open model, `bge-reranker-v2-m3`, the margin is small (+0.02 to +0.03), and on
  SciFact its interval nearly touches zero (+0.001).
- **Drex is within 0.015 nDCG@10 of LLMRerank on Claude Sonnet 5.5 on every set** (pooled over
  600 queries, Drex minus Sonnet = -0.005, 95% CI -0.013 to +0.002). Sonnet is slightly ahead on
  SciFact (0.698 vs 0.684), where it wins 22 queries to Drex's 8, and level on FiQA and NFCorpus,
  at 73x to 84x Drex's cost and about 4x its median latency.
- **LLMRerank on Claude Haiku 5.5 sits between Sonnet and the cross-encoders.** Drex is level with
  it on SciFact and NFCorpus and ahead on FiQA (+0.033, 35 queries to 11); pooled over 600 queries,
  Drex minus Haiku = +0.016 (95% CI +0.005 to +0.027), and Haiku minus Sonnet = -0.021 (-0.032 to
  -0.011). Haiku costs 5.1x to 5.5x Drex (about the same as gpt-5.4-nano, because it writes
  1,200 to 1,400 output tokens per query, mostly thinking) and its median latency is 5x to 7x Drex's.
- LLMRerank on gpt-5.4-nano barely improves on BM25 (+0.018 SciFact, +0.016 FiQA, -0.011 NFCorpus):
  it picks few passages (3.5 to 5.5 of 30 on average) and on 16 to 34 queries per set none at all,
  so most of its ranking stays BM25's (see the caveats).

### Drex probability thresholds

`NaceRerank(min_probability=t)` keeps passages whose probability is at least t. Over every
candidate (6,000 per set), "kept" against "judged relevant":

| Dataset | t | Precision | Recall | Kept per query |
|---|---:|---:|---:|---:|
| SciFact | 0.3 | 22.0% | 96.4% | 3.7 |
| SciFact | 0.5 | 29.5% | 93.5% | 2.7 |
| SciFact | 0.7 | 38.1% | 84.5% | 1.9 |
| SciFact | 0.9 | 64.6% | 63.1% | 0.8 |
| FiQA-2018 | 0.3 | 9.4% | 99.3% | 7.3 |
| FiQA-2018 | 0.5 | 12.9% | 97.8% | 5.2 |
| FiQA-2018 | 0.7 | 17.2% | 94.2% | 3.8 |
| FiQA-2018 | 0.9 | 33.0% | 89.1% | 1.9 |
| NFCorpus | 0.3 | 36.0% | 78.1% | 6.6 |
| NFCorpus | 0.5 | 40.5% | 71.8% | 5.4 |
| NFCorpus | 0.7 | 45.2% | 63.8% | 4.3 |
| NFCorpus | 0.9 | 58.3% | 35.4% | 1.8 |
| All three | 0.3 | 22.0% | 84.6% | 5.8 |
| All three | 0.5 | 27.4% | 79.7% | 4.4 |
| All three | 0.7 | 33.2% | 72.1% | 3.3 |
| All three | 0.9 | 49.1% | 48.6% | 1.5 |

Of the 393 queries (of 600) with a relevant document among their 30 candidates, 1.5% got nothing at
0.5 (SciFact 1.3%, FiQA 0.0%, NFCorpus 2.9%), so a 0.5 cutoff rarely drops every useful passage.
The reverse does not hold as well: of the 207 queries with no judged relevant candidate, only 15%
came back empty at 0.5 (SciFact 11%, FiQA 7%, NFCorpus 32%). Precision here is a lower bound,
because BEIR's judgments are sparse (SciFact has 1.1 relevant documents per query, FiQA 2.7):
passages Drex keeps that nobody judged count as wrong, and on FiQA many retrieved posts plausibly
do help answer the question. Still, on these sets an empty result at 0.5 is a weak "nothing
retrieved helps" signal, and 0.5 keeps 3 to 5 passages per query.

### Reranking systems

| System | Component | Runs on |
|---|---|---|
| `bm25` | the BM25 order itself, no rerank | n/a |
| `drex` | `NaceRerank()` with defaults (`drex-latest`), `apostprocess_nodes`, one request per query | Drex API |
| `cross-encoder-minilm` | LlamaIndex `SentenceTransformerRerank(model="cross-encoder/ms-marco-MiniLM-L-6-v2")`, LlamaIndex's documented example | local, MPS |
| `bge-reranker-base` | the same class with `BAAI/bge-reranker-base`, the model LangChain's `CrossEncoderReranker` docs use | local, MPS |
| `bge-reranker-v2-m3` | the same class with `BAAI/bge-reranker-v2-m3`, a strong open reranker for reference | local, MPS |
| `llm-cheap` | LlamaIndex `LLMRerank` (stock prompt, `choice_batch_size=10`, `top_n=30`) + `OpenAI("gpt-5.4-nano")`, `apostprocess_nodes` | OpenAI API |
| `llm-strong` | the same with `Anthropic("claude-sonnet-5-5")` | Anthropic API |
| `llm-haiku` | the same with `Anthropic("claude-haiku-5-5")`, run on 2026-12-20 | Anthropic API |

Every system gets the same nodes (`TextNode`, id = BEIR document id, text = title + newline +
body). Versions: `llama-index-core` 0.14.25, `sentence-transformers` 6.3.0, `torch` 2.16.0,
`rank-bm25` 0.2.2. Datasets: `BeIR/scifact`, `BeIR/fiqa`, `BeIR/nfcorpus` corpus and queries
and the `-qrels` test splits from HuggingFace (each dataset keeps its own licence: SciFact CC BY
4.0 and ODC-By 1.0, NFCorpus free for academic use, FiQA-2018 none stated; see
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)), cached in `benchmark/.cache`, not committed.

### Reranking caveats

- **BM25 first stage, top 30.** A dense or hybrid retriever would give different candidates and
  higher ceilings; BM25 found a relevant document for 155 of 200 SciFact queries, 98 FiQA and 140
  NFCorpus. This plain BM25 scores below the tuned BM25 in BEIR's published results, so absolute
  numbers are lower than published reranker results; the comparison between rerankers is what this measures.
- **200-query samples**, one run per cell. Differences under about 0.02 nDCG@10 are within noise
  unless the paired interval says otherwise.
- **LLMRerank's parsing.** LlamaIndex's `LLMRerank` asks the LLM to list only the relevant
  documents with a 1-10 score and drops the rest. To get a full ranking, the passages it did not
  pick are placed after the picked ones in BM25 order. Its integer scores tie often; ties keep
  batch order (batches of 10 in BM25 order), then the LLM's own order. gpt-5.4-nano picked nothing
  on 16 (SciFact), 34 (FiQA) and 32 (NFCorpus) queries; Haiku 5.5 on 9, 1 and 17; Sonnet 5.5 on 0, 0 and 3. That behaviour is
  LlamaIndex's default reranker as shipped, not a tuned LLM reranker.
- **Latency** is from one machine (Apple M4 Max). The API systems (Drex and the LLMs) ran 4 queries
  at a time (`--concurrency 4`; `MAX_CONCURRENCY` in `rerank.py` is only a ceiling), LLMRerank's 3
  batches per query in parallel (`apostprocess_nodes`); the local cross-encoders ran one query at a
  time after a warm-up call, so model load is excluded. Drex's latency rises with concurrency (on a
  12-query check, p50 475 ms at 1 in flight, 520 ms at 4, about 1,060 ms at 10).
- **Cross-encoder cost excludes hardware.** "$0 (local)" is the API bill only: they need a machine
  with a GPU or Apple silicon to hit these latencies, and they truncate each pair at 512 tokens
  (LlamaIndex's default), while Drex and the LLMs read whole passages.
- **Token counts differ by tokenizer.** Sonnet 5.5 and Haiku 5.5 report the same input tokens, 1.4x to 1.7x
  what gpt-5.4-nano does for the same prompts; costs use each API's reported usage x list price (`pricing.py`).
  Drex's usage comes from its responses, read through a thin subclass of `NaceRerank`'s own client
  (`rerank.py`); output tokens are reported but not billed.
- **Judgments are sparse and BEIR-specific.** NFCorpus has graded labels (1 or 2) and about 37
  relevant documents per query; the others are binary.

## The HaluEval length shortcut

In HaluEval QA the right answer is short and the hallucinated one is long: median 2 words against
9 in the 250-item random sample (the full file shows the same pattern). The rule "at most 4 words
means faithful" needs no model and no passage, and it scores 93.6% on the random sample (about
94.5% on the full file), more than any system here. The random-sample table therefore partly
measures answer length. The matched set keeps only items whose two answers differ by at most one
word; there the length rule drops to 54.6%, near chance. **The matched set is the faithfulness
result to quote.** The random-sample table is kept for reference.

## Systems

| System | Faithfulness | Routing |
|---|---|---|
| `drex-max-v1.1` | `NaceFaithfulnessEvaluator(model="drex-max-v1.1")`, query included (the default model at the time) | `NaceSingleSelector(model="drex-max-v1.1")` |
| `drex` | `NaceFaithfulnessEvaluator(model="drex-v2.0")`, query included | `NaceSingleSelector(model="drex-v2.0")` |
| `llm-strong` | LlamaIndex `FaithfulnessEvaluator` + `Anthropic("claude-sonnet-5-5")` | LlamaIndex `LLMSingleSelector` + the same LLM |
| `llm-cheap` | LlamaIndex `FaithfulnessEvaluator` + `OpenAI("gpt-5.4-nano")` | LlamaIndex `LLMSingleSelector` + the same LLM |
| `drex-max-v1.1-noquery` | same evaluator on `drex-max-v1.1`, called without the query (matched set only) | n/a |
| `drex-noquery` | same evaluator on `drex-v2.0`, called without the query | n/a |
| `length-rule` | response has at most 4 words, so faithful; no API calls | n/a |

Baselines use LlamaIndex's stock prompts, unmodified, and default sampling. The LLM integrations
(`llama-index-llms-anthropic` 0.12.3, `llama-index-llms-openai` 0.8.3) are in the `benchmark`
dependency group only, not in either package.

## Datasets

- **Faithfulness**: [HaluEval](https://github.com/RUCAIBox/HaluEval) QA (`qa_data.json`), MIT licence.
  Each item gives two examples: the right answer (label: faithful) and the hallucinated answer
  (label: unfaithful), judged against the item's `knowledge` passage. Fixed seed 20261028.
  The random set draws 250 of the 10,000 items. The matched set draws 250 items from those whose
  two answers differ by at most one word and are both at least two words long.
- **Routing**: 320 queries, 80 from each of four public datasets, with one tool per dataset's
  domain (descriptions in `tasks/routing.py`). The tool order is shuffled per query.
  - `math_word_problems`: GSM8K test questions, MIT.
  - `python_programming`: MBPP task descriptions, CC BY 4.0.
  - `biomedical_literature`: PubMedQA (labelled set) questions, MIT.
  - `wikipedia_knowledge`: SQuAD v1.1 dev questions, CC BY-SA 4.0.

Raw datasets are downloaded to `benchmark/.cache` (git-ignored) and are not committed. The
per-example `.jsonl` files hold only ids, labels, predictions and short feedback snippets.
Feedback can quote HaluEval passages; its license notice is reproduced in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Prices (USD per 1M tokens)

Cost = tokens reported in each API response x list price. Nothing was cached, so no cached-input
discount applies. Prices are in `pricing.py`.

| Model | Input | Output | Source | Checked |
|---|---:|---:|---|---|
| drex-max-v1.1 | $0.03 | free | https://console.nace.ai/docs/drex/reference/pricing | 2026-10-29 |
| drex-max-v2 (`drex-latest`, reranking) | $0.04 | free | https://console.nace.ai/docs/drex/reference/pricing | 2026-12-19 |
| drex-v2.0 | $0.06 | free | https://console.nace.ai/docs/drex/reference/pricing | 2026-10-28 |
| claude-sonnet-5-5 | $2.00 | $10.00 | https://www.anthropic.com/pricing | 2026-10-28 |
| claude-haiku-5-5 | $0.10 | $0.50 | https://www.anthropic.com/pricing (prompts up to 100K tokens) | 2026-12-20 |
| gpt-5.4-nano | $0.20 | $1.25 | https://developers.openai.com/api/docs/pricing (standard tier) | 2026-10-28 |

Output tokens include thinking (Anthropic) and reasoning (OpenAI) tokens, as the APIs report them.
Drex bills input tokens only, so its reported output tokens are not priced.

## Caveats

- **Query asymmetry.** LlamaIndex's `FaithfulnessEvaluator` never sends the question to the LLM; it
  judges the bare answer against the passage. Our Drex evaluator includes it. The `-noquery`
  systems remove that difference. On `drex-max-v1.1` the question moves accuracy: matched 93.8%
  with it, 89.8% without (paired interval of the difference +2.2 to +5.8), and ROC-AUC 0.994 vs
  0.952. On `drex-v2.0` the accuracy is the same within noise with or without it (matched 89.0%
  vs 89.2%, random 82.0% vs 83.4%), but ROC-AUC is lower without it (0.914 vs 0.951 matched, 0.808
  vs 0.922 random).
- **One run per cell, no tuning.** Differences of about a point between runs are noise. LlamaIndex's
  prompts are not optimised for these models.
- **Latency** is wall time per decision from one machine, through the provider SDKs including their
  retries. Drex ran at concurrency 16 (its in-flight limit) and the LLMs at 8. The LLM cells ran
  concurrently with each other; the `drex-max-v1.1` cells ran one after another, so queueing is not
  identical. Sonnet 5.5's p95 varies a lot between runs (provider retries or thinking).
- **Routing is easy** (four clearly different domains), so every system is near the ceiling; it
  shows cost and latency, not a hard routing problem.
- **HaluEval** answers are short and the passages are short; it is not a long-document RAG test.
  Its hallucinated answers were generated by ChatGPT.
- LlamaIndex's stock `FaithfulnessEvaluator` passes any reply that contains "yes" (a substring
  check), so a verdict like "not yes" would pass. No example in the matched set was affected.
- LlamaIndex's refine step turns validation failures into the text "Empty Response", which the
  faithfulness evaluator reads as "unfaithful". `run.py` counts such a decision (no recorded LLM
  call, zero tokens, or that feedback) as an error instead.
- `llama-index-llms-anthropic` 0.12.3 calls `MessageParam(...)`, which `anthropic` 2.3.0 exports as
  a Union that cannot be instantiated, so `run.py` sets that name to `dict` before building the LLM.
  Thinking was left at the model default.
- Token counts for the LLM baselines come from LLM-call events inside LlamaIndex
  (`LLMChatEndEvent`), summed per decision. gpt-5.4-nano is listed as Deprecated by OpenAI.

## Reproduce

```bash
export NACE_API_KEY=...        # Drex
export ANTHROPIC_API_KEY=...   # llm-strong, llm-haiku
export OPENAI_API_KEY=...      # llm-cheap
uv run --group benchmark python -m benchmark.run --task faithfulness-matched --system drex-max-v1.1 --concurrency 16
uv run --group benchmark python -m benchmark.run --task routing --system llm-strong --concurrency 8
uv run --group benchmark --with rank-bm25 --with datasets --with sentence-transformers python -m benchmark.run --task rerank --dataset scifact --system drex --concurrency 4
uv run --group benchmark --with rank-bm25 --with datasets --with sentence-transformers python -m benchmark.rerank_report   # rerank tables + rerank-summary.json
uv run --group benchmark pytest benchmark   # metric tests
```

Tasks: `faithfulness`, `faithfulness-matched`, `routing`. Systems: `drex-max-v1.1` (the default
model when these ran), `drex` (pinned to `drex-v2.0`), `llm-strong`, `llm-cheap`, plus `drex-max-v1.1-noquery`,
`drex-noquery` and `length-rule` on the faithfulness tasks. Results are written as
`<task>-<system>.json`; `--limit N` runs the first N examples (written as
`<task>-<system>-limitN.json`).

Reranking: `--task rerank --dataset scifact|fiqa|nfcorpus`, systems `bm25`, `drex`,
`cross-encoder-minilm`, `bge-reranker-base`, `bge-reranker-v2-m3`, `llm-cheap`, `llm-strong`,
`llm-haiku`.
Every rerank API cell ran with `--concurrency 4`. The flag defaults to 8, so pass it to
reproduce the published latencies; runs since 2026-12-20 record the value as `concurrency` in
their JSON. Local models always run one query at a time. Results
are written as `rerank-<dataset>-<system>.json`. The first run of a dataset downloads it and
builds the BM25 candidates (cached in `benchmark/.cache`).
