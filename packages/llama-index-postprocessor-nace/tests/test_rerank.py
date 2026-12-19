"""NaceRerank: one request per query, one yes/no question per node, ranked by probability."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
import llama_index.postprocessor.nace as package
import pytest
from fakes import FakeDrex, Reply, error, ok_body
from llama_index.core.callbacks import CallbackManager, CBEventType, LlamaDebugHandler
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from llama_index.postprocessor.nace import (
    NaceAPIResponseValidationError,
    NaceAuthenticationError,
    NaceRerank,
)
from llama_index.postprocessor.nace._drex import errors
from llama_index.postprocessor.nace._drex.client import DrexClient
from llama_index.postprocessor.nace.base import MAX_PASSAGES_PER_REQUEST

QUERY = "When was the Eiffel Tower built?"


def nodes(*texts: str) -> list[NodeWithScore]:
    return [NodeWithScore(node=TextNode(text=text), score=0.5) for text in texts]


def by_position(probabilities: list[float]) -> Callable[[dict[str, Any]], Reply]:
    """A reply answering question `pN` with `probabilities[N]`."""

    def reply(body: dict[str, Any]) -> Reply:
        overrides = {
            name: {"type": "noul", "noul": probabilities[int(name[1:])]}
            for name in body["questions"]
        }
        return 200, {}, ok_body(body, overrides)

    return reply


@pytest.fixture
def rerank(make_client: Callable[..., DrexClient]) -> Callable[..., NaceRerank]:
    def make(**kwargs: Any) -> NaceRerank:
        return NaceRerank(client=make_client(), **kwargs)

    return make


PREFIX = "Does this passage help answer the question?\n\nPassage:\n"


def test_one_request_with_query_state_and_a_question_per_node(
    drex: FakeDrex, rerank: Callable[..., NaceRerank]
) -> None:
    rerank().postprocess_nodes(nodes("built in 1889", "330 metres"), query_str=QUERY)

    assert len(drex.bodies) == 1
    body = drex.bodies[0]
    assert body["state"] == {"question": QUERY}
    assert body["model"] == "drex-latest"
    assert body["questions"] == {
        "p0": {
            "type": "noul",
            "instructions": PREFIX + "built in 1889",
        },
        "p1": {
            "type": "noul",
            "instructions": PREFIX + "330 metres",
        },
    }
    assert drex.requests[0].headers["x-nace-client"].startswith("llama-index-postprocessor-nace/")


def test_ranks_by_probability_and_scores_nodes(
    drex: FakeDrex, rerank: Callable[..., NaceRerank]
) -> None:
    drex.replies.append(by_position([0.2, 0.9, 0.5]))
    given = nodes("a", "b", "c")

    ranked = rerank().postprocess_nodes(given, query_str=QUERY)

    assert [(n.node.get_content(), n.score) for n in ranked] == [("b", 0.9), ("c", 0.5), ("a", 0.2)]
    assert [n.score for n in given] == [0.5, 0.5, 0.5]  # the caller's nodes are not changed


def test_ties_keep_the_retriever_order(drex: FakeDrex, rerank: Callable[..., NaceRerank]) -> None:
    drex.replies.append(by_position([0.7, 0.7, 0.9]))

    ranked = rerank().postprocess_nodes(nodes("a", "b", "c"), query_str=QUERY)

    assert [n.node.get_content() for n in ranked] == ["c", "a", "b"]


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"top_n": 2}, ["b", "c"]),
        ({"min_probability": 0.5}, ["b", "c"]),
        ({"min_probability": 0.6, "top_n": 5}, ["b"]),
        ({"min_probability": 0.95}, []),
    ],
)
def test_top_n_and_min_probability(
    drex: FakeDrex,
    rerank: Callable[..., NaceRerank],
    options: dict[str, Any],
    expected: list[str],
) -> None:
    drex.replies.append(by_position([0.2, 0.9, 0.5]))

    ranked = rerank(**options).postprocess_nodes(nodes("a", "b", "c"), query_str=QUERY)

    assert [n.node.get_content() for n in ranked] == expected


def test_custom_instructions(drex: FakeDrex, rerank: Callable[..., NaceRerank]) -> None:
    rerank(instructions="Does this passage state a date?").postprocess_nodes(
        nodes("a"), query_bundle=QueryBundle(QUERY)
    )

    assert drex.bodies[0]["questions"]["p0"]["instructions"].startswith(
        "Does this passage state a date?\n\nPassage:\n"
    )


def test_metadata_is_sent_as_embedded(drex: FakeDrex, rerank: Callable[..., NaceRerank]) -> None:
    node = TextNode(
        text="Completed in 1889.",
        metadata={"title": "Eiffel Tower", "path": "/tmp/x"},
        excluded_embed_metadata_keys=["path"],
    )

    rerank().postprocess_nodes([NodeWithScore(node=node)], query_str=QUERY)

    passage = drex.bodies[0]["questions"]["p0"]["instructions"]
    assert "title: Eiffel Tower" in passage
    assert "Completed in 1889." in passage
    assert "/tmp/x" not in passage


def test_no_nodes_sends_nothing(drex: FakeDrex, rerank: Callable[..., NaceRerank]) -> None:
    assert rerank().postprocess_nodes([], query_str=QUERY) == []
    assert drex.bodies == []


@pytest.mark.parametrize("query", [None, "  "])
def test_query_is_required(rerank: Callable[..., NaceRerank], query: str | None) -> None:
    with pytest.raises(ValueError, match="needs a query"):
        rerank().postprocess_nodes(nodes("a"), query_str=query)


def test_long_lists_are_split_into_requests_of_512(
    drex: FakeDrex, rerank: Callable[..., NaceRerank]
) -> None:
    count = MAX_PASSAGES_PER_REQUEST + 3
    drex.replies.append(by_position([0.1] * MAX_PASSAGES_PER_REQUEST))
    drex.replies.append(by_position([0.3, 0.9, 0.2]))

    ranked = rerank(top_n=2).postprocess_nodes(
        nodes(*(f"n{i}" for i in range(count))), query_str=QUERY
    )

    assert [len(body["questions"]) for body in drex.bodies] == [MAX_PASSAGES_PER_REQUEST, 3]
    assert drex.bodies[1]["questions"]["p0"]["instructions"].endswith("n512")
    assert [n.node.get_content() for n in ranked] == ["n513", "n512"]


async def test_async_splits_and_sends_requests_concurrently(
    make_client: Callable[..., DrexClient],
) -> None:
    count = 2 * MAX_PASSAGES_PER_REQUEST + 1
    slow = FakeDrex(delay=0.05)
    client = make_client(http_async_client=httpx.AsyncClient(transport=slow.async_transport()))

    ranked = await NaceRerank(client=client, top_n=1).apostprocess_nodes(
        nodes(*(f"n{i}" for i in range(count))), query_str=QUERY
    )

    assert sorted(len(body["questions"]) for body in slow.bodies) == [1, 512, 512]
    assert len(ranked) == 1
    assert ranked[0].score == 0.9


@pytest.mark.parametrize(
    "answer",
    [None, {"type": "choice", "choice": "x", "probabilities": {"x": 1.0}}],
)
def test_missing_or_wrong_answer_is_refused(
    drex: FakeDrex, rerank: Callable[..., NaceRerank], answer: dict[str, Any] | None
) -> None:
    def reply(body: dict[str, Any]) -> Reply:
        payload = ok_body(body)
        if answer is None:
            del payload["answers"]["p1"]
        else:
            payload["answers"]["p1"] = answer
        return 200, {}, payload

    drex.replies.append(reply)

    # Missing answers are caught here; the SDK already refuses answers of the wrong type.
    with pytest.raises(NaceAPIResponseValidationError):
        rerank().postprocess_nodes(nodes("a", "b"), query_str=QUERY)


def test_drex_errors_propagate(drex: FakeDrex, rerank: Callable[..., NaceRerank]) -> None:
    drex.replies.append(error(401, "Invalid API key", kind="authentication_error"))

    with pytest.raises(NaceAuthenticationError):
        rerank().postprocess_nodes(nodes("a"), query_str=QUERY)


def test_reports_the_rerank_to_callback_handlers(
    drex: FakeDrex, rerank: Callable[..., NaceRerank]
) -> None:
    drex.replies.append(by_position([0.2, 0.9]))
    handler = LlamaDebugHandler()
    reranker = rerank(top_n=1)
    reranker.callback_manager = CallbackManager([handler])

    reranker.postprocess_nodes(nodes("a", "b"), query_str=QUERY)

    (start, end) = handler.get_event_pairs(CBEventType.RERANKING)[0]
    assert start.payload is not None
    assert start.payload["model_name"] == "drex-latest"
    assert end.payload is not None
    assert [n.node.get_content() for n in end.payload["nodes"]] == ["b"]


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"top_n": 0}, "top_n"),
        ({"top_n": True}, "top_n"),
        ({"min_probability": 1.5}, "min_probability"),
        ({"min_probability": -0.1}, "min_probability"),
        ({"instructions": " "}, "instructions"),
    ],
)
def test_invalid_options(options: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        NaceRerank(api_key="nace_sk_test", **options)


def test_foreign_client_refused() -> None:
    import llama_index.selectors.nace._drex.client as other

    with pytest.raises(TypeError, match="DrexClient"):
        NaceRerank(client=other.DrexClient("other", api_key="nace_sk_test"))  # type: ignore[arg-type]


async def test_close_leaves_a_supplied_client_open(
    drex: FakeDrex, make_client: Callable[..., DrexClient]
) -> None:
    client = make_client()
    reranker = NaceRerank(client=client)
    reranker.close()
    await reranker.aclose()

    reranker.postprocess_nodes(nodes("a"), query_str=QUERY)
    assert len(drex.bodies) == 1


async def test_close_owned_client() -> None:
    reranker = NaceRerank(api_key="nace_sk_test")
    reranker.close()
    await reranker.aclose()


def test_class_name_and_serialization() -> None:
    reranker = NaceRerank(api_key="nace_sk_test", top_n=3, min_probability=0.4)

    assert NaceRerank.class_name() == "NaceRerank"
    data = reranker.to_dict()
    assert data["top_n"] == 3
    assert data["min_probability"] == 0.4
    assert "nace_sk_test" not in str(data)


@pytest.mark.parametrize(
    "name",
    [n for n in errors.__all__ if isinstance(getattr(errors, n), type)],
)
def test_public_errors_exported(name: str) -> None:
    assert name in package.__all__
    assert getattr(package, name) is getattr(errors, name)
