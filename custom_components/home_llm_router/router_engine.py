"""Router engine — embedding-based semantic router for home-llm."""
from __future__ import annotations

import logging
import time
from typing import Any

from homeassistant.core import HomeAssistant

from .router_config import BackendInfo, RouteDefinition, RouterConfigData, RoutingResult

_LOGGER = logging.getLogger(__name__)


class EmbeddingClient:
    """OpenAI-compatible embedding API client with response caching."""

    def __init__(self, base_url: str, api_key: str, model: str, dimensions: int) -> None:
        self.base_url = base_url.rstrip("/")
        # Strip common path suffixes so appended /v1/embeddings doesn't duplicate
        for suffix in ("/v1", "/embeddings"):
            if self.base_url.endswith(suffix):
                self.base_url = self.base_url[: -len(suffix)]
        self.api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self._cache: dict[str, list[float]] = {}

    async def embed(self, texts: list[str]) -> list[list[float]]:
        uncached = [(i, t) for i, t in enumerate(texts) if t not in self._cache]
        if uncached:
            vectors = await self._call_api([t for _, t in uncached])
            for (i, text), vec in zip(uncached, vectors):
                self._cache[text] = vec
        return [self._cache[t] for t in texts]

    async def _call_api(self, texts: list[str]) -> list[list[float]]:
        import httpx
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.base_url}/v1/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
                json={
                    "model": self.model,
                    "input": texts,
                    **({"dimensions": self.dimensions} if self.dimensions else {}),
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return [item["embedding"] for item in data["data"]]

    def clear_cache(self) -> None:
        self._cache.clear()


class TaskRouter:
    """Embedding-based semantic router.

    Compares user queries against prototype utterances for each route category
    using cosine similarity, then returns the best-matching backend.
    """

    def __init__(
        self,
        hass: HomeAssistant,
        embedding_client: EmbeddingClient,
        config_store: Any,
    ) -> None:
        self.hass = hass
        self.embedding_client = embedding_client
        self.config_store = config_store
        self._route_prototypes: dict[str, list[list[float]]] = {}
        self._initialized = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    async def initialize(self) -> None:
        config = self.config_store.data
        routes = config.routes
        if not routes:
            self._initialized = True
            return
        all_utterances = []
        route_utterance_count: list[int] = []
        for route in routes:
            all_utterances.extend(route.utterances)
            route_utterance_count.append(len(route.utterances))
        if not all_utterances:
            self._initialized = True
            return
        vectors = await self.embedding_client.embed(all_utterances)
        idx = 0
        for i, route in enumerate(routes):
            count = route_utterance_count[i]
            self._route_prototypes[route.name] = vectors[idx: idx + count]
            idx += count
        self._initialized = True
        _LOGGER.debug("TaskRouter initialized with %d routes, %d utterances", len(routes), len(all_utterances))

    async def route(self, query: str, backends: list[BackendInfo]) -> RoutingResult | None:
        config = self.config_store.data
        routes = config.routes
        if not routes:
            return None
        try:
            query_vec = (await self.embedding_client.embed([query]))[0]
        except Exception:
            _LOGGER.warning("Embedding API call failed, using fallback")
            return None

        # Score each route, track best with priority tiebreak
        best_score = 0.0
        best_route: RouteDefinition | None = None
        for route in routes:
            prototypes = self._route_prototypes.get(route.name, [])
            if not prototypes:
                _LOGGER.debug("Route '%s' has no prototypes (utterances empty or not initialized)", route.name)
            for proto_vec in prototypes:
                score = _cosine_similarity(query_vec, proto_vec)
                # Higher priority (lower number) breaks ties when scores are close
                if (score > best_score + 1e-6) or (
                    abs(score - best_score) < 1e-6
                    and best_route is not None
                    and route.priority < best_route.priority
                ):
                    best_score = score
                    best_route = route

        if best_route is None or best_score < best_route.threshold:
            _LOGGER.debug(
                "No route matched: best=%s score=%.4f threshold=%.2f",
                best_route.name if best_route else "-",
                best_score,
                best_route.threshold if best_route else 0,
            )
            fallback_id = config.fallback
            if fallback_id:
                backend = next((b for b in backends if b.entity_id == fallback_id), None)
                if backend:
                    return RoutingResult(backend=backend, source="fallback", confidence=best_score)
            return None
        _LOGGER.debug(
            "Route matched: %s score=%.4f threshold=%.2f",
            best_route.name, best_score, best_route.threshold,
        )
        backend = next((b for b in backends if b.entity_id == best_route.target), None)
        if not backend:
            fallback_id = config.fallback
            fb = next((b for b in backends if b.entity_id == fallback_id), backends[0] if backends else None)
            if fb:
                return RoutingResult(backend=fb, source="fallback", confidence=best_score)
            return None
        return RoutingResult(
            backend=backend,
            category=best_route.name,
            confidence=best_score,
            source="semantic",
        )


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb + 1e-10)


class KevComplexityGate:
    """Kev (SystemOne) complexity gate.

    Posts one `noul` question to a kev-compatible `/v1/systemone` endpoint and
    returns P(complex) in [0, 1]. Any failure (timeout, HTTP error, malformed
    response) returns None so the caller can fall back to semantic routing.
    """

    DEFAULT_INSTRUCTIONS = (
        "你是智能家居语音助手的前置分类器。判断用户这句话应该交给哪种模型处理。\n"
        "简单任务：单步的设备控制或直接查询（开关灯、调温度、查天气、查传感器状态、播放音乐、设闹钟）。\n"
        "复杂任务：需要多步推理、规划、比较多个选项、解释原因、排查故障、创作或开放式知识问答。"
    )

    def __init__(
        self,
        base_url: str,
        model: str = "kev-latest",
        timeout: float = 10.0,
        threshold: float = 0.5,
        instructions: str = "",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[: -len("/v1")]
        self.model = model or "kev-latest"
        self.timeout = float(timeout)
        self.threshold = float(threshold)
        self.instructions = instructions or self.DEFAULT_INSTRUCTIONS

    async def classify(self, query: str) -> float | None:
        """Return P(complex) in [0, 1], or None when the gate is unreachable."""
        payload = {
            "state": {"query": query},
            "model": self.model,
            "questions": {
                "complexity": {
                    "type": "noul",
                    "instructions": self.instructions,
                    "criteria": {
                        "true": "复杂任务：需要多步推理、规划、比较或解释",
                        "false": "简单任务：单步指令或直接查询",
                    },
                }
            },
        }
        try:
            import httpx

            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(f"{self.base_url}/v1/systemone", json=payload)
                resp.raise_for_status()
                data = resp.json()
            return float(data["answers"]["complexity"]["noul"])
        except Exception as err:  # noqa: BLE001 - gate failure must degrade, not break routing
            _LOGGER.warning("Kev complexity gate failed (%s): %s", type(err).__name__, err)
            return None
