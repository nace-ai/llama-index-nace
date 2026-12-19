"""Reranking: BEIR SciFact, FiQA-2018 and NFCorpus, BM25 top-30 candidates per query.

Source: the BEIR datasets on HuggingFace (`BeIR/<name>` corpus and queries, `BeIR/<name>-qrels`
test split). The HuggingFace dataset cards list CC BY-SA 4.0 for all three; see
`THIRD_PARTY_NOTICES.md`. Raw data is cached in `benchmark/.cache` and never committed.

The first stage is BM25 (`rank_bm25.BM25Okapi`, default k1=1.5, b=0.75) over title + text,
tokenised by lowercasing and splitting on whitespace. That is deliberately plain: the point is
to give every reranker the same candidates, not to build the best first stage. Candidates are
cached in `benchmark/.cache` so every system reranks exactly the same list.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass

from .common import CACHE

SEED = 20261219
N_QUERIES = 200
TOP_K = 30
DATASETS = {"scifact": "scifact", "fiqa": "fiqa", "nfcorpus": "nfcorpus"}


@dataclass(frozen=True)
class Candidate:
    """One BM25 candidate: corpus id, the text every reranker sees, and its BM25 score."""

    doc_id: str
    text: str
    bm25: float


@dataclass(frozen=True)
class RerankExample:
    """A query, its BM25 candidates in BM25 order, and its graded qrels (grade > 0 only)."""

    id: str
    query: str
    candidates: list[Candidate]
    qrels: dict[str, int]


def tokenize(text: str) -> list[str]:
    """Lowercase whitespace tokens: the BM25 tokenizer for both corpus and queries."""
    return text.lower().split()


def doc_text(title: str, text: str) -> str:
    """Title and body as one passage, as every reranker sees it."""
    title = (title or "").strip()
    return f"{title}\n{text}" if title else text


def _build(name: str) -> list[RerankExample]:
    os.environ.setdefault("HF_HOME", str(CACHE / "hf"))
    from datasets import load_dataset
    from rank_bm25 import BM25Okapi

    hf = DATASETS[name]
    corpus = load_dataset(f"BeIR/{hf}", "corpus")["corpus"]
    queries = load_dataset(f"BeIR/{hf}", "queries")["queries"]
    qrels_rows = load_dataset(f"BeIR/{hf}-qrels")["test"]

    qrels: dict[str, dict[str, int]] = {}
    for row in qrels_rows:
        if int(row["score"]) > 0:
            qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = int(row["score"])
    query_text = {str(row["_id"]): row["text"] for row in queries}
    ids = sorted(q for q in qrels if q in query_text)
    picked = sorted(random.Random(SEED).sample(ids, min(N_QUERIES, len(ids))))

    doc_ids = [str(d) for d in corpus["_id"]]
    texts = [doc_text(t, x) for t, x in zip(corpus["title"], corpus["text"], strict=True)]
    bm25 = BM25Okapi([tokenize(t) for t in texts])

    examples = []
    for qid in picked:
        scores = bm25.get_scores(tokenize(query_text[qid]))
        top = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:TOP_K]
        examples.append(
            RerankExample(
                id=qid,
                query=query_text[qid],
                candidates=[Candidate(doc_ids[i], texts[i], float(scores[i])) for i in top],
                qrels=qrels[qid],
            )
        )
    return examples


def load(name: str) -> list[RerankExample]:
    """The sampled queries with their BM25 candidates, built once and cached."""
    path = CACHE / f"rerank-{name}-bm25top{TOP_K}-n{N_QUERIES}-seed{SEED}.json"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        rows = [
            {
                "id": ex.id,
                "query": ex.query,
                "candidates": [[c.doc_id, c.text, c.bm25] for c in ex.candidates],
                "qrels": ex.qrels,
            }
            for ex in _build(name)
        ]
        path.write_text(json.dumps(rows))
    return [
        RerankExample(
            id=row["id"],
            query=row["query"],
            candidates=[Candidate(d, t, s) for d, t, s in row["candidates"]],
            qrels=row["qrels"],
        )
        for row in json.loads(path.read_text())
    ]
