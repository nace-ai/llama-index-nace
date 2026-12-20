"""`NaceRerank`: rerank retrieved nodes by Drex's probability that each one helps."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import nace_sdk
from llama_index.core.bridge.pydantic import ConfigDict, Field, PrivateAttr, field_validator
from llama_index.core.callbacks import CBEventType, EventPayload
from llama_index.core.callbacks.base import EventContext

# LlamaIndex documents this import; the module re-exports it without `__all__`.
from llama_index.core.instrumentation import get_dispatcher  # type: ignore[attr-defined]
from llama_index.core.instrumentation.events.rerank import ReRankEndEvent, ReRankStartEvent
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle

from ._drex.answers import DrexResponse, NoulAnswer
from ._drex.client import MIN_TIMEOUT, DrexClient
from ._drex.errors import NaceAPIResponseValidationError
from ._version import __version__

CLIENT_NAME = f"llama-index-postprocessor-nace/{__version__}"
DEFAULT_INSTRUCTIONS = "Does this passage help answer the question?"
# Drex answers at most 512 questions per request; longer node lists are split.
MAX_PASSAGES_PER_REQUEST = 512
# Drex also caps a whole request at 262,144 tokens on drex-max-v2 (about 4 UTF-8 bytes per token)
# and 4 MiB; 600,000 bytes of questions stays well inside both, with room for the query.
MAX_PASSAGE_BYTES_PER_REQUEST = 600_000
# The most requests `apostprocess_nodes` keeps in flight at once.
MAX_CONCURRENT_REQUESTS = 8

dispatcher = get_dispatcher(__name__)


def _check_client(client: object) -> None:
    if client is not None and not isinstance(client, DrexClient):
        message = (
            "client must be this package's DrexClient; build one per package or pass "
            "api_key/base_url instead."
        )
        raise TypeError(message)


class NaceRerank(BaseNodePostprocessor):
    """Rerank nodes with a Drex decision model instead of a cross-encoder or an LLM.

    Every node becomes one yes/no question about the query ("Does this passage help answer
    the question?"). Nodes are returned by that probability, highest first, with it as their
    `score`. Each passage gets its own probability of helping answer the query, so a threshold
    can keep five passages, one, or none. The other passages in the request and their order can
    shift a score slightly, so choose the `min_probability` threshold on representative queries
    and pin the model (for example `drex-max-v2`) if you rely on it.

    The questions go in one request up to Drex's 512 questions per request and 600,000 bytes of
    questions; longer lists are split in order. A single passage over 600,000 bytes is sent alone
    in its own request, untruncated, and Drex answers or refuses it. `apostprocess_nodes` keeps
    at most 8 requests in flight and stops at the first failure.

    Args:
        top_n: Keep at most this many nodes (1 or more). `None` keeps every node that passes
            `min_probability`.
        min_probability: Drop nodes whose probability is below this (0 to 1). `None` drops none.
        instructions: The yes/no question asked about each passage.
        model: The Drex model; `None` uses `NACE_DEFAULT_DECISION_MODEL`, else `drex-latest`.
        base_url: The API origin; `None` uses `NACE_BASE_URL`, else Nace. A custom `base_url`
            needs the provider's `api_key`; OpenRouter uses `OPENROUTER_API_KEY`.
        timeout: Seconds per request, at least 60.
        client: A prepared `DrexClient`, instead of `model`, `base_url`, `timeout` and
            `client_kwargs`; the fields then show its settings.
        client_kwargs: Passed to the `DrexClient` this object builds (`api_key`,
            `max_retries`, `openrouter`, `default_headers`, ...). They are not serialized:
            `to_dict()` keeps `top_n`, `min_probability`, `instructions`, `model`, `base_url`
            and `timeout`, never the API key, so pass `api_key=` to `from_dict()` unless the
            environment supplies it.

    """

    model_config = ConfigDict(validate_assignment=True)

    top_n: int | None = Field(
        default=None, ge=1, description="Most nodes to return; None keeps all."
    )
    min_probability: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Lowest probability a node needs to be kept; None keeps all.",
    )
    instructions: str = Field(
        default=DEFAULT_INSTRUCTIONS, description="The yes/no question asked about each passage."
    )
    # The client is built from these once, so they can't change afterwards.
    model: str | None = Field(
        default=None,
        frozen=True,
        description="Drex model id; None uses NACE_DEFAULT_DECISION_MODEL, else drex-latest.",
    )
    base_url: str | None = Field(
        default=None,
        frozen=True,
        description="API origin; None uses NACE_BASE_URL, else Nace.",
    )
    timeout: float = Field(
        default=MIN_TIMEOUT, frozen=True, description="Seconds per request, at least 60."
    )

    _client: DrexClient = PrivateAttr()
    _owns_client: bool = PrivateAttr()

    def __init__(
        self,
        top_n: int | None = None,
        min_probability: float | None = None,
        instructions: str = DEFAULT_INSTRUCTIONS,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = MIN_TIMEOUT,
        client: DrexClient | None = None,
        **client_kwargs: Any,
    ) -> None:
        _check_client(client)
        if client is not None:
            if model is not None or base_url is not None or timeout != MIN_TIMEOUT or client_kwargs:
                message = "pass either client or the client's settings (model, base_url, ...)."
                raise ValueError(message)
            model, base_url, timeout = client.model, client.base_url, client.timeout
        # Validate the fields before building a client, so a bad option leaves nothing open.
        super().__init__(
            top_n=top_n,
            min_probability=min_probability,
            instructions=instructions,
            model=model.strip() if isinstance(model, str) else model,
            base_url=base_url,
            timeout=timeout,
        )
        self._owns_client = client is None
        self._client = client or DrexClient(
            CLIENT_NAME, model=model, base_url=base_url, timeout=timeout, **client_kwargs
        )

    @field_validator("top_n", mode="before")
    @classmethod
    def _top_n_not_bool(cls, value: object) -> object:
        if isinstance(value, bool):
            message = "top_n must be a positive integer or None."
            raise ValueError(message)
        return value

    @field_validator("instructions")
    @classmethod
    def _instructions_not_blank(cls, value: str) -> str:
        if not value.strip():
            message = "instructions must not be empty."
            raise ValueError(message)
        return value

    @classmethod
    def class_name(cls) -> str:
        """The name LlamaIndex serializes this component under."""
        return "NaceRerank"

    def close(self) -> None:
        """Close the HTTP client this object created; a supplied `client` stays open."""
        if self._owns_client:
            self._client.close()

    async def aclose(self) -> None:
        """Close the HTTP clients this object created; a supplied `client` stays open."""
        if self._owns_client:
            await self._client.aclose()

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        query = _query(query_bundle)
        if not nodes:
            return []
        with self._events(nodes, query) as event:
            passages = self._passages(nodes)
            probabilities: list[float] = []
            # One request at a time, so the first failure stops the rest.
            for chunk in _passage_chunks(passages):
                response = self._client.ask(*_request(query, passages, chunk))
                probabilities += _probabilities(response, len(chunk))
            return self._ranked(nodes, probabilities, event)

    async def _apostprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        query = _query(query_bundle)
        if not nodes:
            return []
        with self._events(nodes, query) as event:
            passages = self._passages(nodes)
            chunks = _passage_chunks(passages)
            semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

            async def ask(chunk: range) -> list[float]:
                await semaphore.acquire()
                response = await self._client.aask(*_request(query, passages, chunk))
                probabilities = _probabilities(response, len(chunk))
                # Released on success only: after a failure no waiting request takes the slot
                # before the task group cancels it.
                semaphore.release()
                return probabilities

            # The task group cancels the other requests, sent or waiting, when one fails.
            try:
                async with asyncio.TaskGroup() as group:
                    tasks = [group.create_task(ask(chunk)) for chunk in chunks]
            except BaseExceptionGroup as failure:
                raise failure.exceptions[0] from None
            probabilities = [p for task in tasks for p in task.result()]
            return self._ranked(nodes, probabilities, event)

    @contextmanager
    def _events(self, nodes: list[NodeWithScore], query: str) -> Iterator[EventContext]:
        """Report the rerank to LlamaIndex instrumentation and callback handlers."""
        model = self._client.resolve_model(has_images=False)
        dispatcher.event(
            ReRankStartEvent(
                query=query, nodes=nodes, top_n=self.top_n or len(nodes), model_name=model
            )
        )
        with self.callback_manager.event(
            CBEventType.RERANKING,
            payload={
                EventPayload.NODES: nodes,
                EventPayload.MODEL_NAME: model,
                EventPayload.QUERY_STR: query,
                EventPayload.TOP_K: self.top_n,
            },
        ) as event:
            yield event

    def _passages(self, nodes: Sequence[NodeWithScore]) -> list[str]:
        """The question instructions for each node: the yes/no question, then the passage."""
        return [
            f"{self.instructions}\n\nPassage:\n"
            f"{node.node.get_content(metadata_mode=MetadataMode.EMBED)}"
            for node in nodes
        ]

    def _ranked(
        self, nodes: list[NodeWithScore], probabilities: list[float], event: EventContext
    ) -> list[NodeWithScore]:
        # Stable sort: ties keep the retriever's order. New objects, so the caller's nodes keep
        # their retrieval scores.
        order = sorted(range(len(nodes)), key=lambda i: -probabilities[i])
        ranked = [
            NodeWithScore(node=nodes[i].node, score=probabilities[i])
            for i in order
            if self.min_probability is None or probabilities[i] >= self.min_probability
        ][: self.top_n]
        event.on_end(payload={EventPayload.NODES: ranked})
        dispatcher.event(ReRankEndEvent(nodes=ranked))
        return ranked


def _query(query_bundle: QueryBundle | None) -> str:
    if query_bundle is None or not query_bundle.query_str.strip():
        message = "NaceRerank needs a query: pass query_str or query_bundle."
        raise ValueError(message)
    return query_bundle.query_str


def _chunks(sizes: Sequence[int], max_count: int, max_bytes: int) -> list[range]:
    """Split items, in order, into runs of at most `max_count` items and `max_bytes` bytes.

    Greedy: a run closes when the next item would take it over either limit. An item larger
    than `max_bytes` goes alone in its own run.
    """
    chunks: list[range] = []
    start = total = 0
    for i, size in enumerate(sizes):
        if i > start and (i - start >= max_count or total + size > max_bytes):
            chunks.append(range(start, i))
            start, total = i, 0
        total += size
    if start < len(sizes):
        chunks.append(range(start, len(sizes)))
    return chunks


def _passage_chunks(passages: Sequence[str]) -> list[range]:
    """The requests to send: Drex's question limit, and a byte budget for the request size."""
    sizes = [len(passage.encode()) for passage in passages]
    return _chunks(sizes, MAX_PASSAGES_PER_REQUEST, MAX_PASSAGE_BYTES_PER_REQUEST)


def _request(
    query: str, passages: Sequence[str], chunk: range
) -> tuple[dict[str, str], dict[str, nace_sdk.Noul]]:
    """The query as state and one yes/no question per passage, named `p0`, `p1`, ..."""
    questions = {
        f"p{i}": nace_sdk.Noul(instructions=passages[index]) for i, index in enumerate(chunk)
    }
    return {"question": query}, questions


def _probabilities(response: DrexResponse, count: int) -> list[float]:
    probabilities: list[float] = []
    for i in range(count):
        answer = response.answers.get(f"p{i}")
        if not isinstance(answer, NoulAnswer):
            message = "Drex returned no yes/no answer for a passage."
            raise NaceAPIResponseValidationError(message)
        probabilities.append(answer.noul)
    return probabilities
