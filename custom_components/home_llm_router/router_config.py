"""Data models for the Router Agent configuration."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EmbeddingConfig:
    """Embedding service configuration (OpenAI-compatible API)."""

    base_url: str
    api_key: str
    model: str
    dimensions: int = 1024

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EmbeddingConfig | None:
        if not data or not data.get("base_url") or not data.get("model"):
            return None
        return cls(
            base_url=data["base_url"],
            api_key=data.get("api_key", ""),
            model=data["model"],
            dimensions=int(data.get("dimensions", 1024)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "api_key": self.api_key,
            "model": self.model,
            "dimensions": self.dimensions,
        }


@dataclass
class RouteDefinition:
    """A single routing category with utterance prototypes."""

    name: str
    label: str
    target: str  # entity_id of the target backend
    threshold: float = 0.70
    utterances: list[str] = field(default_factory=list)
    priority: int = 100  # lower = higher priority, used as tiebreaker when scores are close

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RouteDefinition:
        return cls(
            name=data["name"],
            label=data.get("label", data["name"]),
            target=data["target"],
            threshold=float(data.get("threshold", 0.70)),
            utterances=list(data.get("utterances", [])),
            priority=int(data.get("priority", 100)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "target": self.target,
            "threshold": self.threshold,
            "utterances": list(self.utterances),
            "priority": self.priority,
        }


@dataclass
class ComplexityGateConfig:
    """Kev (SystemOne) complexity gate configuration.

    When enabled, every request is classified as simple or complex by the kev
    decision service (POST {base_url}/v1/systemone, noul question "complexity").
    P(complex) >= threshold goes to complex_target, otherwise simple_target.
    Both targets are entity_ids chosen from the added models list.
    """

    enabled: bool = False
    base_url: str = ""
    model: str = "kev-latest"
    timeout: float = 10.0
    threshold: float = 0.5
    simple_target: str = ""
    complex_target: str = ""
    instructions: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ComplexityGateConfig | None:
        if not data or not isinstance(data, dict):
            return None
        return cls(
            enabled=bool(data.get("enabled", False)),
            base_url=str(data.get("base_url", "")),
            model=str(data.get("model", "kev-latest")),
            timeout=float(data.get("timeout", 10.0)),
            threshold=float(data.get("threshold", 0.5)),
            simple_target=str(data.get("simple_target", "")),
            complex_target=str(data.get("complex_target", "")),
            instructions=str(data.get("instructions", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "base_url": self.base_url,
            "model": self.model,
            "timeout": self.timeout,
            "threshold": self.threshold,
            "simple_target": self.simple_target,
            "complex_target": self.complex_target,
            "instructions": self.instructions,
        }


@dataclass
class RouterConfigData:
    """Complete router configuration."""

    embedding: EmbeddingConfig | None = None
    routes: list[RouteDefinition] = field(default_factory=list)
    fallback: str | None = None  # fallback backend entity_id
    complexity: ComplexityGateConfig | None = None  # optional kev complexity gate

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RouterConfigData:
        raw_embedding = data.get("embedding")
        embedding = EmbeddingConfig.from_dict(raw_embedding) if raw_embedding else None
        raw_routes = data.get("routes", [])
        return cls(
            embedding=embedding,
            routes=[RouteDefinition.from_dict(r) for r in raw_routes],
            fallback=data.get("fallback"),
            complexity=ComplexityGateConfig.from_dict(data.get("complexity")),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "embedding": self.embedding.to_dict() if self.embedding else None,
            "routes": [r.to_dict() for r in self.routes],
        }
        if self.fallback:
            result["fallback"] = self.fallback
        if self.complexity:
            result["complexity"] = self.complexity.to_dict()
        return result


@dataclass
class BackendInfo:
    """Runtime info about a discovered backend agent."""

    entity_id: str
    name: str
    model_name: str = ""


@dataclass
class RoutingResult:
    """Result of a routing decision."""

    backend: BackendInfo
    category: str | None = None
    confidence: float = 0.0
    source: str = "semantic"  # "semantic" | "fallback" | "cache" | "kev-simple" | "kev-complex"
