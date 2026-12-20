"""The `rerank` task: `python -m benchmark.run --task rerank --dataset scifact --system drex`.

Every system reranks the same BM25 top-30 candidates (`tasks/rerank.py`) and returns a full
ranking of all 30; nDCG@10, Recall@10 and MRR@10 are computed on it. Results go to
`results/rerank-<dataset>-<system>.json`, with per-query rows in `.jsonl.gz`;
`rerank_report.py` compares them.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import math
import platform
import time
from collections.abc import Awaitable, Callable
from datetime import date
from pathlib import Path
from typing import Any

from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from . import metrics
from .pricing import PRICES, Price
from .run import Outcome, _usage, build_llm, run_all
from .tasks import rerank as data

SYSTEMS = {
    "bm25": "none (BM25 order, no rerank)",
    "drex": "drex-latest",
    "cross-encoder-minilm": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    "bge-reranker-base": "BAAI/bge-reranker-base",
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
    "llm-cheap": "gpt-5.4-nano",
    "llm-strong": "claude-sonnet-5-5",
    "llm-haiku": "claude-haiku-5-5",
}
CROSS_ENCODERS = ("cross-encoder-minilm", "bge-reranker-base", "bge-reranker-v2-m3")
LLM_SYSTEMS = ("llm-cheap", "llm-strong", "llm-haiku")
# Local models run one query at a time so latency is the model's, not a queue's. For the API
# systems these are ceilings on --concurrency, not the value used: the published rerank results
# ran every API system at --concurrency 4, and each run records the value it used.
MAX_CONCURRENCY = {"drex": 16, "llm-cheap": 8, "llm-strong": 8, "llm-haiku": 8}
# LlamaIndex's LLMRerank default batch size; 30 candidates make 3 LLM calls per query.
CHOICE_BATCH_SIZE = 10
FREE = Price(0.0, 0.0, "runs locally; no API cost (hardware not priced)", "2026-12-19")


def nodes_for(ex: data.RerankExample) -> list[NodeWithScore]:
    """The candidates as LlamaIndex nodes, id = corpus id, score = BM25, in BM25 order."""
    return [
        NodeWithScore(node=TextNode(id_=c.doc_id, text=c.text), score=c.bm25) for c in ex.candidates
    ]


def complete_ranking(picked: list[str], candidates: list[str]) -> list[str]:
    """`picked` first (deduplicated, unknown ids dropped), then the rest in candidate order.

    LLMRerank returns only the passages the LLM chose; the ones it left out are ranked after
    them in BM25 order, so every system yields a full ranking of the same candidates.
    """
    known = set(candidates)
    seen: set[str] = set()
    head: list[str] = []
    for d in picked:
        if d in known and d not in seen:
            seen.add(d)
            head.append(d)
    return head + [d for d in candidates if d not in seen]


def _drex_client() -> Any:
    """`NaceRerank`'s own client, subclassed only to record each response's usage and model."""
    from llama_index.postprocessor.nace._drex.client import DrexClient
    from llama_index.postprocessor.nace.base import CLIENT_NAME

    class CountingClient(DrexClient):
        async def aask(self, *args: Any, **kwargs: Any) -> Any:
            response = await super().aask(*args, **kwargs)
            sink = _usage.get()
            if sink is not None:
                sink.append((response.usage.input_tokens or 0, response.usage.output_tokens or 0))
                _models.add(response.model)
            return response

    return CountingClient(CLIENT_NAME)


_models: set[str] = set()


def build(system: str) -> tuple[Callable[[data.RerankExample], Awaitable[Outcome]], str]:
    """A coroutine that reranks one query, and the device it runs on."""
    if system == "bm25":

        async def bm25(ex: data.RerankExample) -> Outcome:
            ranked = [c.doc_id for c in ex.candidates]
            return Outcome(ranked, extra={"scores": [c.bm25 for c in ex.candidates]})

        return bm25, "none"

    if system in CROSS_ENCODERS:
        from llama_index.core.postprocessor import SentenceTransformerRerank

        reranker: Any = SentenceTransformerRerank(model=SYSTEMS[system], top_n=data.TOP_K)
        device = str(reranker.device)
        # Warm up (model load, MPS kernels) outside the timed calls.
        reranker.postprocess_nodes(
            [NodeWithScore(node=TextNode(text="warm up"))], query_str="warm up"
        )

        async def local(ex: data.RerankExample) -> Outcome:
            start = time.perf_counter()
            out = reranker.postprocess_nodes(nodes_for(ex), query_bundle=QueryBundle(ex.query))
            ms = (time.perf_counter() - start) * 1000
            return Outcome(
                [n.node.node_id for n in out],
                latency_ms=ms,
                extra={"scores": [float(n.score) for n in out]},
            )

        return local, device

    if system == "drex":
        from llama_index.postprocessor.nace import NaceRerank

        reranker = NaceRerank(client=_drex_client())

        async def drex(ex: data.RerankExample) -> Outcome:
            sink: list[tuple[int, int]] = []
            _usage.set(sink)
            start = time.perf_counter()
            out = await reranker.apostprocess_nodes(
                nodes_for(ex), query_bundle=QueryBundle(ex.query)
            )
            ms = (time.perf_counter() - start) * 1000
            tokens = (sum(t[0] for t in sink), sum(t[1] for t in sink))
            if not sink or tokens[0] == 0:
                msg = f"no Drex usage was recorded (calls={len(sink)})"
                raise RuntimeError(msg)
            return Outcome(
                [n.node.node_id for n in out],
                tokens=tokens,
                latency_ms=ms,
                calls=len(sink),
                extra={"scores": [n.score for n in out]},
            )

        return drex, "api"

    from llama_index.core.postprocessor import LLMRerank

    reranker = LLMRerank(
        llm=build_llm(SYSTEMS[system]), choice_batch_size=CHOICE_BATCH_SIZE, top_n=data.TOP_K
    )

    async def llm(ex: data.RerankExample) -> Outcome:
        sink: list[tuple[int, int]] = []
        _usage.set(sink)
        start = time.perf_counter()
        out = await reranker.apostprocess_nodes(nodes_for(ex), query_bundle=QueryBundle(ex.query))
        ms = (time.perf_counter() - start) * 1000
        tokens = (sum(t[0] for t in sink), sum(t[1] for t in sink))
        expected = math.ceil(len(ex.candidates) / CHOICE_BATCH_SIZE)
        if len(sink) != expected or tokens == (0, 0):
            msg = f"expected {expected} LLM calls with usage, recorded {len(sink)}"
            raise RuntimeError(msg)
        picked = [n.node.node_id for n in out]
        ranked = complete_ranking(picked, [c.doc_id for c in ex.candidates])
        scores = {n.node.node_id: n.score for n in out}
        return Outcome(
            ranked,
            tokens=tokens,
            latency_ms=ms,
            calls=len(sink),
            extra={"scores": [scores.get(d) for d in ranked], "n_picked": len(set(picked))},
        )

    return llm, "api"


def _timed(fn: Callable[[data.RerankExample], Awaitable[Outcome]]) -> Any:
    """Fill in wall time for systems that don't time themselves (BM25)."""

    async def one(ex: data.RerankExample) -> Outcome:
        start = time.perf_counter()
        out = await fn(ex)
        if out.latency_ms == 0.0:
            out.latency_ms = (time.perf_counter() - start) * 1000
        return out

    return one


def ranking_of(ex: data.RerankExample, o: Outcome) -> list[str]:
    """The system's ranking; a failed query falls back to BM25 order (and counts in n_errors)."""
    return o.pred if o.error is None else [c.doc_id for c in ex.candidates]


def per_query(ex: data.RerankExample, ranked: list[str]) -> dict[str, float]:
    """nDCG@10, Recall@10 and MRR@10 of one ranking."""
    return {
        "ndcg10": metrics.ndcg_at_k(ranked, ex.qrels, 10),
        "recall10": metrics.recall_at_k(ranked, ex.qrels, 10),
        "mrr10": metrics.mrr_at_k(ranked, ex.qrels, 10),
    }


def summarise(
    dataset: str,
    system: str,
    device: str,
    examples: list[data.RerankExample],
    outcomes: list[Outcome],
    concurrency: int,
) -> dict[str, Any]:
    """The aggregate record for one dataset and system."""
    model = SYSTEMS[system]
    if system == "drex":
        price = PRICES["drex-max-v2"]
    elif system in LLM_SYSTEMS:
        price = PRICES[model]
    else:
        price = FREE
    ok = [o for o in outcomes if o.error is None]
    scores = [per_query(ex, ranking_of(ex, o)) for ex, o in zip(examples, outcomes, strict=True)]

    def mean(key: str) -> float:
        return sum(s[key] for s in scores) / len(scores)

    lat = [o.latency_ms for o in ok] or [math.nan]
    cost = metrics.usd_per_1k(
        [o.tokens for o in ok] or [(0, 0)],
        input_per_m=price.input_per_m,
        output_per_m=price.output_per_m,
    )

    def nn(x: float) -> float | None:
        return None if math.isnan(x) else x

    errors = [o.error for o in outcomes if o.error]
    record: dict[str, Any] = {
        "task": "rerank",
        "dataset": dataset,
        "system": system,
        "model": model,
        "served_model": sorted(_models) or None,
        "device": device,
        "machine": f"{platform.machine()} {platform.platform()}",
        "first_stage": f"BM25Okapi top-{data.TOP_K}, lowercase whitespace tokens",
        # Queries in flight at once; latency depends on it.
        "concurrency": concurrency,
        "n": len(outcomes),
        "n_errors": len(errors),
        "ndcg10": mean("ndcg10"),
        "recall10": mean("recall10"),
        "mrr10": mean("mrr10"),
        "usd_per_1k": cost,
        "usd_total": cost * len(ok) / 1000,
        "price": {"input_per_m": price.input_per_m, "output_per_m": price.output_per_m},
        "input_tokens_mean": sum(o.tokens[0] for o in ok) / max(len(ok), 1),
        "output_tokens_mean": sum(o.tokens[1] for o in ok) / max(len(ok), 1),
        "p50_ms": nn(metrics.percentile(lat, 50)),
        "p95_ms": nn(metrics.percentile(lat, 95)),
        "date": date.today().isoformat(),
        "error_samples": sorted(set(errors))[:5],
    }
    if system in LLM_SYSTEMS:
        picked = [o.extra.get("n_picked", 0) for o in ok]
        record["mean_picked"] = sum(picked) / max(len(picked), 1)
        record["queries_none_picked"] = sum(p == 0 for p in picked)
    return record


def example_row(ex: data.RerankExample, o: Outcome) -> dict[str, Any]:
    """One per-query record: ids, ranking (all candidates), scores, metrics, labels; no text."""
    ranked = ranking_of(ex, o)
    scores = o.extra.get("scores") if o.error is None else None
    return {
        "id": ex.id,
        "ranked": ranked,
        "scores": [None if s is None else round(float(s), 6) for s in scores] if scores else None,
        "qrels": ex.qrels,
        **{k: round(v, 6) for k, v in per_query(ex, ranked).items()},
        "input_tokens": o.tokens[0],
        "output_tokens": o.tokens[1],
        "latency_ms": round(o.latency_ms, 1),
        "calls": o.calls,
        "n_picked": o.extra.get("n_picked"),
        "error": o.error,
    }


def main(dataset: str, system: str, limit: int | None, concurrency: int, out: Path) -> None:
    """Run one rerank cell and write its JSON and JSONL."""
    examples = data.load(dataset)
    if limit:
        examples = examples[:limit]
    fn, device = build(system)
    concurrency = min(concurrency, MAX_CONCURRENCY.get(system, 1))
    print(f"rerank / {dataset} / {system}: {len(examples)} queries, device={device}")
    outcomes = asyncio.run(run_all(_timed(fn), examples, concurrency))
    record = summarise(dataset, system, device, examples, outcomes, concurrency)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"-limit{limit}" if limit else ""
    path = out / f"rerank-{dataset}-{system}{suffix}.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    rows = [example_row(ex, o) for ex, o in zip(examples, outcomes, strict=True)]
    # Gzipped: the per-query rows of 24 cells are ~4 MB as text.
    records = path.with_name(path.stem + ".jsonl.gz")
    text = "".join(json.dumps(r) + "\n" for r in rows)
    records.write_bytes(gzip.compress(text.encode(), mtime=0))
    print(json.dumps(record, indent=2))
