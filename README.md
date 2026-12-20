<p align="center">
  <a href="https://nace.ai"><picture><source media="(prefers-color-scheme: dark)" srcset="https://console.nace.ai/brand/nace-logo-white.svg"><img src="https://console.nace.ai/brand/nace-logo-black.svg" alt="Nace" height="40"></picture></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://www.llamaindex.ai"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/run-llama/.github/1dbae62d04e42b27e15972bf295078c43aa56c63/logos/llamaindex-light.png"><img src="https://raw.githubusercontent.com/run-llama/.github/1dbae62d04e42b27e15972bf295078c43aa56c63/logos/llamaindex-dark.png" alt="LlamaIndex" height="40"></picture></a>
</p>

<h1 align="center">Drex for LlamaIndex</h1>

<p align="center">
  <a href="https://github.com/nace-ai/llama-index-nace/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/nace-ai/llama-index-nace/ci.yml?branch=main&amp;label=CI&amp;logo=github" alt="CI status"></a>
  <a href="https://github.com/nace-ai/llama-index-nace/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

LlamaIndex integrations for [Nace](https://nace.ai)'s Drex decision models. Drex scores the options and returns calibrated probabilities instead of writing text that gets parsed.

| Package | Provides |
|---|---|
| [`llama-index-evaluation-nace`](packages/llama-index-evaluation-nace) | `NaceFaithfulnessEvaluator`, `NaceRelevancyEvaluator`, `NaceCorrectnessEvaluator`: replace your LLM judge |
| [`llama-index-selectors-nace`](packages/llama-index-selectors-nace) | `NaceSingleSelector`, `NaceMultiSelector` for `RouterQueryEngine` and Workflows |
| [`llama-index-readers-nace`](packages/llama-index-readers-nace) | `NaceReader`: parse files into `Document` objects with NDI |
| [`llama-index-postprocessor-nace`](packages/llama-index-postprocessor-nace) | `NaceRerank`: rerank retrieved nodes by the probability that each one helps answer the query |

Evaluators: Drex gives each judgement as a probability, and Drex Max reads images (charts, screenshots) from `ImageNode` sources. Selectors: every answer is one of your options with a probability, so low confidence can fall back or go to a human.

## Install

```
pip install llama-index-evaluation-nace llama-index-selectors-nace llama-index-readers-nace llama-index-postprocessor-nace
```

Each package installs on its own too.

Set `NACE_API_KEY`. The default model is `drex-latest`, Drex's alias for its newest model (`drex-max-v2` today, which reads text and images; `nace-ai/drex-max-v2` on OpenRouter). `drex-latest` moves with each Drex release, so pass a version such as `model="drex-max-v2"` (or set `NACE_DEFAULT_DECISION_MODEL`) if you need results that never change.

## Backends and credentials

| Backend | Configuration | Key |
|---|---|---|
| Nace (default) | nothing, or `base_url="https://console.nace.ai"` | `NACE_API_KEY` |
| OpenRouter | `base_url="https://openrouter.ai/api/v1"` | `OPENROUTER_API_KEY` (only for `https://openrouter.ai` on port 443), or `api_key=`; never `NACE_API_KEY` |
| On-prem or another host | set `NACE_BASE_URL` and `NACE_API_KEY` together, or pass both `base_url=` and that provider's `api_key=` | the key you set for that host |

```python
import os

from llama_index.evaluation.nace import NaceFaithfulnessEvaluator

evaluator = NaceFaithfulnessEvaluator(
    base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"]
)
```

- The legacy `DREX_API_KEY` and `DREX_BASE_URL` are read when the `NACE_` variable is unset or blank.
- A custom `base_url=` without `api_key=` is refused before any request, so an ambient Nace key can't be sent to a host you named in code.
- The ambient `OPENROUTER_API_KEY` is only used for `https://openrouter.ai` on port 443. The same host over `http`, or on another port, needs an explicit `api_key=`.
- Internal deployment headers (and the matching cookie, which is removed from the `Cookie` header only; your other cookies and your cookie jar are untouched) are only sent to `https://console.nace.ai` and `https://drex.nace.ai`.
- When you pass `http_client` / `http_async_client`, Drex requests on them refuse redirects to another origin (scheme, host or port); your other requests on those clients are untouched.
- Set `openrouter=True` for an OpenRouter-format host other than `openrouter.ai`, and pass its key as `api_key=`. In OpenRouter mode (the flag, or the host `openrouter.ai`) the Nace key is never used, not even when `NACE_BASE_URL` points at that host: the client takes `api_key=`, or `OPENROUTER_API_KEY` for `https://openrouter.ai`, and otherwise refuses to start.

## Quick start

```python
from llama_index.evaluation.nace import NaceFaithfulnessEvaluator
from llama_index.selectors.nace import NaceSingleSelector
```

See [`examples/`](examples) for scripts and notebooks (`make examples`).

## Documents (NDI)

`NaceReader` turns a file into Markdown `Document` objects with NDI (Nace Document Intelligence) Parse:

```python
from llama_index.readers.nace import NaceReader

documents = NaceReader().load_data("report.pdf")
```

A local file is uploaded, parsed and then deleted from your Nace account; see the [package README](packages/llama-index-readers-nace). NDI is not available through OpenRouter.

## Benchmark

### Reranking

`NaceRerank` (`drex-latest`, served as `drex-max-v2`) against the rerankers LlamaIndex documents,
on 200 test queries from each of two BEIR sets, SciFact and FiQA-2018. Every system reranks the
same BM25 top-30 candidates. December 2026; method and caveats in
[`benchmark/README.md`](benchmark/README.md#reranking).

| System | nDCG@10 SciFact | FiQA | $ per 1k queries | p50 latency |
|---|---:|---:|---:|---:|
| BM25, no reranker | 0.548 | 0.173 | | |
| **Drex (`NaceRerank`)** | **0.684** | **0.296** | $0.32 to $0.46 | 392 to 508 ms |
| `SentenceTransformerRerank`, ms-marco-MiniLM-L-6-v2 | 0.639 | 0.246 | local | 50 ms (M4 Max) |
| bge-reranker-base | 0.640 | 0.235 | local | 311 to 325 ms (M4 Max) |
| bge-reranker-v2-m3 | 0.658 | 0.265 | local | 976 to 980 ms (M4 Max) |
| `LLMRerank`, gpt-5.4-nano | 0.566 | 0.189 | $1.77 to $2.33 | 1.2 to 1.3 s |
| `LLMRerank`, Claude Haiku 5.5 | 0.674 | 0.264 | $1.76 to $2.45 | 2.8 to 2.9 s |
| `LLMRerank`, Claude Sonnet 5.5 | 0.698 | 0.295 | $23.66 to $38.32 | 1.5 to 2.1 s |

Drex beats every cross-encoder on both sets (paired bootstrap 95% intervals exclude zero).
It is within 0.015 nDCG@10 of `LLMRerank` on Claude Sonnet 5.5 on each set (pooled over 400
queries, Drex minus Sonnet = -0.006, 95% CI -0.016 to +0.004); Sonnet is slightly ahead on
SciFact, where it wins 22 queries to Drex's 8, at 73x-84x the cost and about 4x the median latency.
Against `LLMRerank` on Claude Haiku 5.5, Drex is level on SciFact and ahead on FiQA (pooled, Drex
minus Haiku = +0.021, 95% CI +0.006 to +0.037), at about a fifth of Haiku's cost and 5x to 7x
lower median latency.
The benchmark also has NFCorpus results; NFCorpus is licensed for academic use only, so they are
for research and not cited here.

### Evaluators and selectors

Measured against LlamaIndex's own `FaithfulnessEvaluator` and `LLMSingleSelector`, with the Drex models of October 2026 (`drex-max-v1.1`, then the default, and `drex-v2.0`); the current default, `drex-latest`, has not been benchmarked on these tasks. Faithfulness uses 500 length-matched HaluEval QA examples
(HaluEval's right answers are much shorter than its hallucinated ones, so an "at most 4 words"
rule alone scores 93.6% on a random sample and 54.6% on the matched set). Routing uses 320 public
queries over four domains. Method, prices and caveats are in
[`benchmark/README.md`](benchmark/README.md).

| Task | System | Accuracy | $ per 1k decisions | p50 latency |
|---|---|---:|---:|---:|
| Faithfulness (matched) | Drex (drex-max-v1.1, then the default) | 93.8% (ROC-AUC 0.994) | $0.0076 | 559 ms |
| Faithfulness (matched) | Drex (drex-max-v1.1), question withheld | 89.8% (ROC-AUC 0.952) | $0.0067 | 550 ms |
| Faithfulness (matched) | Drex (drex-v2.0) | 89.0% (ROC-AUC 0.951) | $0.0115 | 481 ms |
| Faithfulness (matched) | Claude Sonnet 5.5 | 90.0% | $1.29 | 1256 ms |
| Faithfulness (matched) | gpt-5.4-nano | 76.6% | $0.0712 | 860 ms |
| Routing | Drex (drex-max-v1.1, then the default) | 98.1% | $0.0064 | 495 ms |
| Routing | Drex (drex-v2.0) | 97.2% | $0.0090 | 480 ms |
| Routing | Claude Sonnet 5.5 | 97.8% | $1.69 | 1672 ms |
| Routing | gpt-5.4-nano | 95.9% | $0.1064 | 1214 ms |

With drex-max-v1.1, faithfulness checks scored 93.8% against 90.0% for LlamaIndex's
evaluator on Sonnet 5.5, at about 1/169 the cost and 2.2x faster. That gap comes from our
evaluator also reading the question, which LlamaIndex's does not send: given the same inputs,
drex-max-v1.1 is on par with Sonnet 5.5 (89.8% vs 90.0%). On routing, drex-max-v1.1 and Sonnet
5.5 are within sampling error (98.1% vs 97.8%), at about 1/264 the cost. Against gpt-5.4-nano,
drex-max-v1.1 is 17.2 points more accurate on matched faithfulness at about 1/9 the cost.
drex-v2.0 is less accurate and, at $0.06 against $0.03 per 1M tokens, about 1.5x the cost.
Latency is wall time from one machine, one run per cell (see the benchmark caveats). Drex has since retired `drex-max-v1.1` and `drex-v2.0` and answers both with `drex-max-v2`, the model behind `drex-latest` today.

## Security

Versions 0.1.0 and 0.1.1 could send `NACE_API_KEY` (or `DREX_API_KEY`) to a custom `base_url` or to OpenRouter, and could forward internal deployment headers to other hosts, including through an HTTP client that follows redirects. Upgrade to 0.1.2. If you used a custom `base_url` or OpenRouter while `NACE_API_KEY` was set, revoke that key in Nace Console and create a new one; upgrading cannot revoke a key that already reached another host.

See the [changelog](https://github.com/nace-ai/llama-index-nace/blob/main/CHANGELOG.md) for the full list of changes.

## Releasing

The default model is `drex-latest`, so a new Drex model needs no package release. When the
packages' pinned facts change (a new OpenRouter id, an image limit, or a different default), update
them by hand:

1. Set `DEFAULT_MODEL` in every `_drex/client.py` copy
   (`packages/*/llama_index/*/nace/_drex/client.py`, one per package).
   `scripts/check_drex_sync.py` (run in CI) fails unless the copies are identical.
2. In the same file, check the pinned facts for the new model: `TEXT_ONLY_MODELS`,
   `MAX_IMAGES`, `IMAGE_MODEL`, and `OPENROUTER_DEFAULT_MODEL` (move it once OpenRouter
   lists the new model). Question caps are left to Drex.
3. Update the unit and live tests that name the default model.
4. Add the model's list price to `benchmark/pricing.py`, add it as a system in
   `benchmark/run.py`, run it on every task, and update `benchmark/README.md` and the headline
   in this README.
5. Update the docs that name the default or quote the benchmark: the package READMEs, the
   LlamaIndex page in the Drex docs (https://console.nace.ai/docs), and re-run the notebooks in
   `examples/` so their saved outputs show the new model.
6. Bump `_version.py` in every package that ships the changed `_drex/` copy: each ships its own,
   so a default-model change needs a release of every package. The selectors and evaluation
   packages are released together with the same version number; the reader and postprocessor
   packages each have their own version number and are released separately. The tests read the client name from `__version__`, so the
   bump needs no test change.
7. Add the release to `CHANGELOG.md` and tag `selectors-vX.Y.Z`, `evaluation-vX.Y.Z`,
   `readers-vX.Y.Z` or `postprocessor-vX.Y.Z`; `.github/workflows/release.yml` checks the
   tag against `_version.py`, builds and publishes to PyPI.

First release of a new package: an owner of the PyPI project namespace must add a pending trusted
publisher (repo `nace-ai/llama-index-nace`, workflow `release.yml`, environment `pypi`) before
pushing the tag.
