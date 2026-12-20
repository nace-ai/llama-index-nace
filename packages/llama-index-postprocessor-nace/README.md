<p align="center">
  <a href="https://nace.ai"><picture><source media="(prefers-color-scheme: dark)" srcset="https://console.nace.ai/brand/nace-logo-white.svg"><img src="https://console.nace.ai/brand/nace-logo-black.svg" alt="Nace" height="40"></picture></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://www.llamaindex.ai"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/run-llama/.github/1dbae62d04e42b27e15972bf295078c43aa56c63/logos/llamaindex-light.png"><img src="https://raw.githubusercontent.com/run-llama/.github/1dbae62d04e42b27e15972bf295078c43aa56c63/logos/llamaindex-dark.png" alt="LlamaIndex" height="40"></picture></a>
</p>

<h1 align="center">Drex for LlamaIndex</h1>

<p align="center"><code>llama-index-postprocessor-nace</code></p>

A LlamaIndex reranker backed by Drex decision models from [Nace](https://nace.ai). `NaceRerank` asks Drex, for every retrieved node, "Does this passage help answer the question?" and ranks the nodes by the probability of yes. A typical candidate list goes in one request; there is no model to download and no GPU to run.

## Install

```
pip install llama-index-postprocessor-nace
```

Set `NACE_API_KEY`. Optional: `NACE_BASE_URL`, `NACE_DEFAULT_DECISION_MODEL`. For OpenRouter, pass `base_url="https://openrouter.ai/api/v1"` and set `OPENROUTER_API_KEY`. See *Backends and credentials* in the [repository README](https://github.com/nace-ai/llama-index-nace#backends-and-credentials).

The default model is `drex-latest`, Drex's alias for its newest model (`drex-max-v2` today). Pin a version such as `model="drex-max-v2"` if you need results that never change.

## Usage

```python
from llama_index.postprocessor.nace import NaceRerank

query_engine = index.as_query_engine(
    similarity_top_k=20,
    node_postprocessors=[NaceRerank(top_n=5)],
)
```

Or on its own:

```python
reranker = NaceRerank(top_n=5)
nodes = reranker.postprocess_nodes(retrieved_nodes, query_str="How long do refunds take?")
nodes[0].score  # Drex's probability that this passage helps answer the question
```

`apostprocess_nodes()` is the async version.

## Options

| Argument | Default | Meaning |
|---|---|---|
| `top_n` | `None` | Keep at most this many nodes. `None` keeps every node that passes `min_probability`. |
| `min_probability` | `None` | Drop nodes whose probability is below this. |
| `instructions` | `"Does this passage help answer the question?"` | The yes/no question asked about each passage. |
| `model` | `None` | The Drex model. `None` uses `NACE_DEFAULT_DECISION_MODEL`, else `drex-latest`. |
| `base_url` | `None` | The API origin. `None` uses `NACE_BASE_URL`, else Nace. |
| `timeout` | `60` | Seconds per request, at least 60. |
| `api_key`, `max_retries`, `default_headers`, ... | | Passed to the Drex client, as in the other `llama-index-*-nace` packages. |

`to_dict()` keeps `top_n`, `min_probability`, `instructions`, `model`, `base_url` and `timeout`, and never the API key or the other client arguments; `NaceRerank.from_dict(data, api_key=...)` rebuilds it (the key may also come from the environment). `top_n`, `min_probability` and `instructions` are checked again when you assign them; `model`, `base_url` and `timeout` are fixed once the client is built.

## Cut off by probability, not only by count

Each node's score is Drex's probability that this passage helps answer the query. Each passage gets its own probability of helping answer the query, so a threshold can keep five passages, one, or none. The other passages in the request and their order can shift a score slightly, so choose the `min_probability` threshold on representative queries and pin the model (for example `drex-max-v2`) if you rely on it:

```python
# Keep only passages Drex thinks are useful, up to 5. May return none.
NaceRerank(top_n=5, min_probability=0.5)
```

On SciFact and FiQA, a 0.5 cut-off kept 95% of the relevant candidates and 3.9 passages per query on average (from 30); 0.9 kept 1.3 passages, and 43% of the kept passages were judged relevant against 18% at 0.5 (BEIR judgments are sparse, so true precision is higher). If nothing passes, treat it as a hint to retrieve again or answer with care, not as proof that the answer isn't there.

## Benchmark

200 test queries from each of two BEIR sets, SciFact and FiQA-2018, BM25 top-30 candidates, nDCG@10:

| Reranker | SciFact | FiQA | $ per 1k queries |
|---|---:|---:|---:|
| BM25, no reranker | 0.548 | 0.173 | |
| **`NaceRerank`** | **0.684** | **0.296** | $0.32 to $0.46 |
| `SentenceTransformerRerank` (ms-marco-MiniLM-L-6-v2) | 0.639 | 0.246 | runs locally |
| bge-reranker-v2-m3 | 0.658 | 0.265 | runs locally |
| `LLMRerank` on Claude Haiku 5.5 | 0.674 | 0.264 | $1.76 to $2.45 |
| `LLMRerank` on Claude Sonnet 5.5 | 0.698 | 0.295 | $23.66 to $38.32 |

`NaceRerank` is within 0.015 nDCG@10 of Sonnet 5.5 on both sets, at 73-84x lower cost, and level with or
ahead of Haiku 5.5 (+0.010 SciFact, +0.033 FiQA) at about a fifth of Haiku's cost. Method, latency, significance and caveats: [`benchmark/README.md`](https://github.com/nace-ai/llama-index-nace/blob/main/benchmark/README.md#reranking).

## How it works

One `POST /v1/systemone` request per query, billed per input token: the query is the `state`, and each node is one yes/no (`noul`) question whose instructions hold the passage text, named `p0`, `p1`, .... Node text is read with LlamaIndex's `MetadataMode.EMBED`, as LlamaIndex's own rerankers do. Drex answers up to 512 questions per request and caps a request's size, so a request closes at 512 passages or 600,000 bytes of questions (UTF-8), and longer lists are split in order. A single passage over 600,000 bytes is sent alone in its own request, untruncated; Drex answers it or refuses it as too long. `apostprocess_nodes` sends up to 8 requests at a time and stops the rest at the first failure; `postprocess_nodes` sends them one after another. Nodes with equal probabilities keep the retriever's order. An `ImageNode` is scored on its text only (empty for a bare image); the image is not sent. The returned `NodeWithScore` objects are new; your input nodes keep their retrieval scores.

Errors are the same typed exceptions as the other packages (`NaceAuthenticationError`, `NaceInsufficientCreditError`, `NaceRateLimitError`, ...), exported from `llama_index.postprocessor.nace`.

## License

MIT
