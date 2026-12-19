"""`NaceRerank`: rerank retrieved nodes by Drex's probability that each one helps."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import nace_sdk
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.callbacks import CBEventType, EventPayload
from llama_index.core.callbacks.base import EventContext

# LlamaIndex documents this import; the module re-exports it without `__all__`.
from llama_index.core.instrumentation import get_dispatcher  # type: ignore[attr-defined]
from llama_index.core.instrumentation.events.rerank import ReRankEndEvent, ReRankStartEvent
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle

from ._drex.answers import DrexResponse, NoulAnswer
from ._drex.client import DrexClient
from ._drex.errors import NaceAPIResponseValidationError
from ._version import __version__

CLIENT_NAME = f"llama-index-postprocessor-nace/{__version__}"
DEFAULT_INSTRUCTIONS = "Does this passage help answer the question?"
# Drex answers at most 512 questions per request; longer node lists are split.
MAX_PASSAGES_PER_REQUEST = 512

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
    the question?"), all asked in one request. Nodes are returned by that probability, highest
    first, with it as their `score`. A passage's probability depends only on the query and
    that passage, not on the other candidates, so `min_probability` means the same on every
    query.

    Args:
        top_n: Keep at most this many nodes. `None` keeps every node that passes
            `min_probability`.
        min_probability: Drop nodes whose probability is below this (0 to 1). `None` drops none.
        instructions: The yes/no question asked about each passage.
        client: A prepared `DrexClient`. Otherwise one is built from `client_kwargs`
            (`api_key`, `base_url`, `model`, `timeout`, ...). A custom `base_url` needs the
            provider's `api_key`; OpenRouter uses `OPENROUTER_API_KEY`.

    """

    top_n: int | None = Field(default=None, description="Most nodes to return; None keeps all.")
    min_probability: float | None = Field(
        default=None, description="Lowest probability a node needs to be kept; None keeps all."
    )
    instructions: str = Field(
        default=DEFAULT_INSTRUCTIONS, description="The yes/no question asked about each passage."
    )

    _client: DrexClient = PrivateAttr()
    _owns_client: bool = PrivateAttr()

    def __init__(
        self,
        top_n: int | None = None,
        min_probability: float | None = None,
        instructions: str = DEFAULT_INSTRUCTIONS,
        client: DrexClient | None = None,
        **client_kwargs: Any,
    ) -> None:
        if top_n is not None and (isinstance(top_n, bool) or top_n < 1):
            message = f"top_n must be a positive integer or None (got {top_n!r})."
            raise ValueError(message)
        if min_probability is not None and not 0.0 <= min_probability <= 1.0:
            message = f"min_probability must be between 0 and 1 (got {min_probability})."
            raise ValueError(message)
        if not instructions.strip():
            message = "instructions must not be empty."
            raise ValueError(message)
        _check_client(client)
        super().__init__(top_n=top_n, min_probability=min_probability, instructions=instructions)
        self._owns_client = client is None
        self._client = client if client is not None else DrexClient(CLIENT_NAME, **client_kwargs)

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
            probabilities = [
                p
                for batch in _batches(nodes)
                for p in self._probabilities(
                    self._client.ask(*self._request(query, batch)), len(batch)
                )
            ]
            return self._ranked(nodes, probabilities, event)

    async def _apostprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        query = _query(query_bundle)
        if not nodes:
            return []
        with self._events(nodes, query) as event:
            batches = _batches(nodes)
            responses = await asyncio.gather(
                *(self._client.aask(*self._request(query, batch)) for batch in batches)
            )
            probabilities = [
                p
                for response, batch in zip(responses, batches, strict=True)
                for p in self._probabilities(response, len(batch))
            ]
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

    def _request(
        self, query: str, nodes: Sequence[NodeWithScore]
    ) -> tuple[dict[str, str], dict[str, nace_sdk.Noul]]:
        """The query as state and one yes/no question per passage, named `p0`, `p1`, ..."""
        questions = {
            f"p{i}": nace_sdk.Noul(
                instructions=f"{self.instructions}\n\nPassage:\n"
                f"{node.node.get_content(metadata_mode=MetadataMode.EMBED)}"
            )
            for i, node in enumerate(nodes)
        }
        return {"question": query}, questions

    @staticmethod
    def _probabilities(response: DrexResponse, count: int) -> list[float]:
        probabilities: list[float] = []
        for i in range(count):
            answer = response.answers.get(f"p{i}")
            if not isinstance(answer, NoulAnswer):
                message = "Drex returned no yes/no answer for a passage."
                raise NaceAPIResponseValidationError(message)
            probabilities.append(answer.noul)
        return probabilities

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


def _batches(nodes: list[NodeWithScore]) -> list[list[NodeWithScore]]:
    return [
        nodes[start : start + MAX_PASSAGES_PER_REQUEST]
        for start in range(0, len(nodes), MAX_PASSAGES_PER_REQUEST)
    ]
