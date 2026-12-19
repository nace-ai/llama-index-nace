"""Live reranking against Drex. Invented passages only."""

from __future__ import annotations

import pytest
from conftest import live_options
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.postprocessor.nace import NaceRerank

pytestmark = pytest.mark.live

QUERY = "How long does a refund take to reach my card?"
PASSAGES = [
    "Our office is closed on public holidays.",
    "Refunds are sent to the original card and arrive within 5 to 10 business days.",
    "You can change your delivery address until the order ships.",
    "Refunds over $500 need a manager's approval before they are sent.",
]


def nodes() -> list[NodeWithScore]:
    return [NodeWithScore(node=TextNode(text=text), score=0.0) for text in PASSAGES]


def test_rerank_puts_the_answer_first() -> None:
    reranker = NaceRerank(top_n=2, **live_options())

    ranked = reranker.postprocess_nodes(nodes(), query_str=QUERY)

    assert len(ranked) == 2
    assert ranked[0].node.get_content() == PASSAGES[1]
    assert ranked[0].score is not None
    assert ranked[0].score > 0.5


async def test_threshold_drops_unrelated_passages() -> None:
    reranker = NaceRerank(min_probability=0.5, **live_options())

    ranked = await reranker.apostprocess_nodes(nodes(), query_str=QUERY)

    texts = [n.node.get_content() for n in ranked]
    assert PASSAGES[1] in texts
    assert PASSAGES[0] not in texts
    assert PASSAGES[2] not in texts
