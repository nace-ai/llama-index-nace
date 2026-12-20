"""NaceRerank: one request per query, one yes/no question per node, ranked by probability."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx
import llama_index.postprocessor.nace as package
import pytest
from fakes import FakeDrex, Reply, error, ok_body
from llama_index.core.bridge.pydantic import ValidationError
from llama_index.core.callbacks import CallbackManager, CBEventType, LlamaDebugHandler
from llama_index.core.schema import ImageNode, NodeWithScore, QueryBundle, TextNode
from llama_index.postprocessor.nace import (
    NaceAPIResponseValidationError,
    NaceAuthenticationError,
    NaceRerank,
    base,
)
from llama_index.postprocessor.nace._drex import errors
from llama_index.postprocessor.nace._drex.client import DrexClient
from llama_index.postprocessor.nace.base import (
    MAX_CONCURRENT_REQUESTS,
    MAX_PASSAGE_BYTES_PER_REQUEST,
    MAX_PASSAGES_PER_REQUEST,
    _chunks,
)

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


def by_number(body: dict[str, Any]) -> Reply:
    """A reply answering each passage `n<i>` with `i / 10_000`, wherever it sits in the request."""
    overrides = {
        name: {"type": "noul", "noul": int(q["instructions"].rsplit("n", 1)[1]) / 10_000}
        for name, q in body["questions"].items()
    }
    return 200, {}, ok_body(body, overrides)


class AsyncDrex:
    """An async fake Drex that yields to the event loop while answering, to count concurrency."""

    def __init__(self, *, fail_first: bool = False) -> None:
        self.fail_first = fail_first
        self.bodies: list[dict[str, Any]] = []
        self.in_flight = 0
        self.peak_in_flight = 0

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            if self.fail_first and len(self.bodies) == 1:
                status, _, payload = error(401, "Invalid API key", kind="authentication_error")
                return httpx.Response(status, json=payload)
            await asyncio.sleep(0.01)
            return httpx.Response(200, json=by_number(body)[2])
        finally:
            self.in_flight -= 1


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


def test_chunks_close_at_512_passages() -> None:
    assert _chunks([1] * 512, 512, 600_000) == [range(512)]
    assert _chunks([1] * 513, 512, 600_000) == [range(512), range(512, 513)]
    assert _chunks([], 512, 600_000) == []


def test_chunks_close_at_the_byte_budget() -> None:
    chunks = _chunks([4_000] * 300, 512, MAX_PASSAGE_BYTES_PER_REQUEST)

    assert len(chunks) >= 2
    assert all(4_000 * len(c) <= MAX_PASSAGE_BYTES_PER_REQUEST for c in chunks)
    assert [i for c in chunks for i in c] == list(range(300))


def test_an_oversize_passage_goes_alone() -> None:
    assert _chunks([10, 10, 1_000, 10], 512, 100) == [range(2), range(2, 3), range(3, 4)]
    assert _chunks([1_000], 512, 100) == [range(1)]


def test_passage_size_is_utf8_bytes_not_characters(
    drex: FakeDrex, rerank: Callable[..., NaceRerank], monkeypatch: pytest.MonkeyPatch
) -> None:
    # 100 characters, 300 bytes: the budget below fits one such passage per request, not two.
    text = "\u20ac" * 100
    budget = 2 * len((PREFIX + text).encode()) - 1
    assert 2 * len(PREFIX + text) < budget
    monkeypatch.setattr(base, "MAX_PASSAGE_BYTES_PER_REQUEST", budget)

    rerank().postprocess_nodes(nodes(text, text), query_str=QUERY)

    assert [len(body["questions"]) for body in drex.bodies] == [1, 1]


def test_long_passages_are_split_by_bytes(
    drex: FakeDrex, rerank: Callable[..., NaceRerank]
) -> None:
    passage = "x" * 4_000
    rerank().postprocess_nodes(nodes(*[passage] * 300), query_str=QUERY)

    assert len(drex.bodies) >= 2
    assert sum(len(body["questions"]) for body in drex.bodies) == 300
    for body in drex.bodies:
        sent = sum(len(q["instructions"].encode()) for q in body["questions"].values())
        assert sent <= MAX_PASSAGE_BYTES_PER_REQUEST


def test_ranking_maps_uneven_chunks_back_to_their_nodes(
    drex: FakeDrex, rerank: Callable[..., NaceRerank], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Passages of 1 to 5 hundred bytes under a 700-byte budget: requests of uneven length.
    texts = [f"{'y' * (100 * (1 + i * 3 % 5))} n{i}" for i in range(20)]
    monkeypatch.setattr(base, "MAX_PASSAGE_BYTES_PER_REQUEST", 700)
    drex.replies.extend([by_number] * 20)

    ranked = rerank().postprocess_nodes(nodes(*texts), query_str=QUERY)

    assert len({len(body["questions"]) for body in drex.bodies}) > 1
    assert [n.node.get_content() for n in ranked] == texts[::-1]
    assert [n.score for n in ranked] == [i / 10_000 for i in reversed(range(20))]


async def test_async_keeps_at_most_8_requests_in_flight_and_maps_results(
    make_client: Callable[..., DrexClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(base, "MAX_PASSAGES_PER_REQUEST", 2)
    fake = AsyncDrex()
    client = make_client(http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(fake)))
    texts = [f"n{i}" for i in range(41)]

    ranked = await NaceRerank(client=client).apostprocess_nodes(nodes(*texts), query_str=QUERY)

    assert len(fake.bodies) == 21
    assert fake.peak_in_flight == MAX_CONCURRENT_REQUESTS
    assert [n.node.get_content() for n in ranked] == texts[::-1]


async def test_async_stops_at_the_first_failure(
    make_client: Callable[..., DrexClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(base, "MAX_PASSAGES_PER_REQUEST", 1)
    fake = AsyncDrex(fail_first=True)
    client = make_client(http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(fake)))

    with pytest.raises(NaceAuthenticationError):
        await NaceRerank(client=client).apostprocess_nodes(
            nodes(*(f"n{i}" for i in range(20))), query_str=QUERY
        )

    # Requests still waiting for a slot when the first one failed are never sent.
    assert len(fake.bodies) <= MAX_CONCURRENT_REQUESTS
    await asyncio.sleep(0.05)
    assert len(fake.bodies) <= MAX_CONCURRENT_REQUESTS


async def test_async_no_nodes_sends_nothing(
    drex: FakeDrex, rerank: Callable[..., NaceRerank]
) -> None:
    assert await rerank().apostprocess_nodes([], query_str=QUERY) == []
    assert drex.bodies == []


def test_image_nodes_are_scored_on_their_text(
    drex: FakeDrex, rerank: Callable[..., NaceRerank]
) -> None:
    image = ImageNode(image="aGVsbG8=", text="")

    rerank().postprocess_nodes([NodeWithScore(node=image)], query_str=QUERY)

    assert drex.bodies[0]["questions"]["p0"]["instructions"] == PREFIX
    assert "images" not in drex.bodies[0]["state"]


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
        ({"model": " "}, "model"),
        ({"timeout": 5}, "timeout"),
    ],
)
def test_invalid_options(options: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        NaceRerank(api_key="nace_sk_test", **options)


@pytest.mark.parametrize(
    ("name", "value"),
    [("top_n", 0), ("top_n", True), ("min_probability", 1.5), ("instructions", " ")],
)
def test_invalid_assignment_is_refused(name: str, value: object) -> None:
    reranker = NaceRerank(api_key="nace_sk_test", top_n=3)

    with pytest.raises(ValidationError, match=name):
        setattr(reranker, name, value)
    assert reranker.top_n == 3


def test_client_settings_cannot_change_after_construction() -> None:
    reranker = NaceRerank(api_key="nace_sk_test")

    with pytest.raises(ValidationError, match="frozen"):
        reranker.model = "drex-max-v2"


def test_foreign_client_refused() -> None:
    class DrexClient:  # another package's copy, which this package can't use
        model = None

    with pytest.raises(TypeError, match="DrexClient"):
        NaceRerank(client=DrexClient())  # type: ignore[arg-type]


def test_client_and_client_settings_are_exclusive(make_client: Callable[..., DrexClient]) -> None:
    with pytest.raises(ValueError, match="either client"):
        NaceRerank(client=make_client(), model="drex-max-v2")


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
    reranker = NaceRerank(
        api_key="nace_sk_test",
        top_n=3,
        min_probability=0.4,
        instructions="Is this passage on topic?",
        model="drex-max-v2",
        base_url="https://drex.test",
        timeout=90,
    )

    assert NaceRerank.class_name() == "NaceRerank"
    data = reranker.to_dict()
    assert "nace_sk_test" not in str(data)

    copy = NaceRerank.from_dict(data, api_key="nace_sk_other")

    assert (copy.top_n, copy.min_probability, copy.instructions) == (
        3,
        0.4,
        "Is this passage on topic?",
    )
    assert (copy.model, copy.base_url, copy.timeout) == ("drex-max-v2", "https://drex.test", 90)
    assert copy._client.resolve_model(has_images=False) == "drex-max-v2"
    assert copy._client.base_url == "https://drex.test"
    assert copy._client.timeout == 90


def test_supplied_client_settings_show_in_fields(make_client: Callable[..., DrexClient]) -> None:
    reranker = NaceRerank(client=make_client(model="drex-max-v2", timeout=75))

    assert (reranker.model, reranker.base_url, reranker.timeout) == (
        "drex-max-v2",
        "https://drex.test",
        75,
    )


@pytest.mark.parametrize(
    "name",
    [n for n in errors.__all__ if isinstance(getattr(errors, n), type)],
)
def test_public_errors_exported(name: str) -> None:
    assert name in package.__all__
    assert getattr(package, name) is getattr(errors, name)
