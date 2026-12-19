<p align="center">
  <a href="https://nace.ai"><picture><source media="(prefers-color-scheme: dark)" srcset="https://console.nace.ai/brand/nace-logo-white.svg"><img src="https://console.nace.ai/brand/nace-logo-black.svg" alt="Nace" height="40"></picture></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://www.llamaindex.ai"><picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/run-llama/.github/1dbae62d04e42b27e15972bf295078c43aa56c63/logos/llamaindex-light.png"><img src="https://raw.githubusercontent.com/run-llama/.github/1dbae62d04e42b27e15972bf295078c43aa56c63/logos/llamaindex-dark.png" alt="LlamaIndex" height="40"></picture></a>
</p>

<h1 align="center">Drex for LlamaIndex</h1>

<p align="center"><code>llama-index-postprocessor-nace</code></p>

A LlamaIndex reranker backed by Drex decision models from [Nace](https://nace.ai). `NaceRerank` asks Drex, for every retrieved node, "Does this passage help answer the question?" and ranks the nodes by the probability of yes. All nodes go in one request; there is no model to download and no GPU to run.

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
| `model`, `api_key`, `base_url`, `timeout`, ... | | Passed to the Drex client, as in the other `llama-index-*-nace` packages. |

## Cut off by probability, not only by count

Each node's score is Drex's probability that this passage helps answer the query. It depends only on the query and that passage, not on the other candidates, so a threshold means the same on every query:

```python
# Keep only passages Drex thinks are useful, up to 5. May return none.
NaceRerank(top_n=5, min_probability=0.5)
```

An empty result is a signal in itself: the retrieved passages probably don't answer the question, so you can say so, retrieve again, or skip the LLM call.

## How it works

One `POST /v1/systemone` request per query, billed per input token: the query is the `state`, and each node is one yes/no (`noul`) question whose instructions hold the passage text, named `p0`, `p1`, .... Node text is read with LlamaIndex's `MetadataMode.EMBED`, as LlamaIndex's own rerankers do. Drex answers up to 512 questions per request, so longer lists are split (sent concurrently by `apostprocess_nodes`). Nodes with equal probabilities keep the retriever's order. The returned `NodeWithScore` objects are new; your input nodes keep their retrieval scores.

Errors are the same typed exceptions as the other packages (`NaceAuthenticationError`, `NaceInsufficientCreditError`, `NaceRateLimitError`, ...), exported from `llama_index.postprocessor.nace`.

## License

MIT
