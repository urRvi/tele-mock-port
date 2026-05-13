"""Modular query expansion: synonyms, domain terms, and optional generative phrasing."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class QueryExpansionConfig:
    """Configurable layers; all local, no API keys."""

    synonym_phrases: Dict[str, str] = field(default_factory=dict)
    domain_keywords: Dict[str, List[str]] = field(default_factory=dict)
    contextual_tail: str = (
        "operational behavior architecture constraints dependencies failure modes"
    )
    max_extra_words: int = 36
    dedupe: bool = True


def default_expansion_config() -> QueryExpansionConfig:
    """
    Rich hand-authored expansions for a technical corpus (assessment demo).
    Layered: phrase synonym → domain injection → light contextual tail.
    """
    syns = {
        "peak load": (
            "traffic spikes burst traffic high concurrency surge capacity "
            "load shedding queue depth SLO autoscaling horizontal scale-out"
        ),
        "security": (
            "authentication authorization identity JWT OAuth2 RBAC "
            "encryption in transit TLS 1.3 secrets management audit"
        ),
        "scale": (
            "horizontal scaling vertical scaling capacity planning replica count "
            "stateless services connection pools shard autoscaling policies"
        ),
        "backup": (
            "disaster recovery RPO RTO point-in-time restore replication "
            "cross-region redundancy immutable backups failover"
        ),
        "monitor": (
            "observability metrics logs traces SLIs SLOs alerting dashboards "
            "Prometheus Grafana OpenTelemetry incident response"
        ),
        "gpu": (
            "GPU inference model serving batching latency throughput "
            "TensorRT mixed precision autoscaling inference nodes"
        ),
        "ci/cd": (
            "continuous integration delivery GitOps pipelines canary "
            "blue-green rollbacks supply chain security signed artifacts"
        ),
    }
    domain = {
        "kubernet|hpa|pod": [
            "kubernetes",
            "hpa",
            "control-plane",
            "scheduling",
            "resource-requests-limits",
        ],
        "redis|cache": ["redis", "cache-aside", "ttl", "eviction", "hot-keys"],
        "kafka|queue|message": ["kafka", "partition", "consumer-group", "backpressure"],
        "istio|servicemesh|mtls": ["istio", "mTLS", "traffic-management", "sidecar"],
        "api gateway|rate limit": ["api-gateway", "rate-limit", "quota", "throttling"],
        "database|replicat|failover": ["replication", "failover", "read-replica", "split-brain"],
        "tls|encrypt": ["tls", "certificate-rotation", "cipher-suites"],
        "prometheus|grafana|otel": ["prometheus", "grafana", "otel", "sli", "slo"],
    }
    return QueryExpansionConfig(
        synonym_phrases=syns,
        domain_keywords=domain,
    )


def _token_set(text: str) -> Set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def expand_query(
    query: str,
    config: QueryExpansionConfig,
    generative_hook: Optional[Callable[[str], str]] = None,
) -> str:
    """
    Apply synonym map, domain keyword injection, optional generative hook, then tail.
    ``generative_hook`` is optional (tests); production demo uses rule layers only here,
    while ``MockVertexGenerativeModel`` calls this function for the expansion prompt path.
    """
    q = query.strip()
    if not q:
        return q

    pieces: List[str] = [q]
    low = q.lower()

    for needle, expansion in config.synonym_phrases.items():
        if needle in low:
            pieces.append(expansion)
            low = low.replace(needle, " ")
            logger.debug("Synonym expansion matched: %r", needle)

    tokens = _token_set(q)
    for pattern, kws in config.domain_keywords.items():
        if re.search(pattern, q, re.IGNORECASE):
            pieces.extend(kws)
            logger.debug("Domain injection matched: %r", pattern)

    if generative_hook:
        try:
            extra = generative_hook(q).strip()
            if extra:
                pieces.append(extra)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Generative hook failed: %s", exc)

    merged = " ".join(pieces)
    if config.dedupe:
        seen: Set[str] = set()
        out_words: List[str] = []
        for w in merged.split():
            lw = w.lower()
            if lw in seen:
                continue
            seen.add(lw)
            out_words.append(w)
        merged = " ".join(out_words)

    words = merged.split()
    if len(words) > config.max_extra_words + len(query.split()):
        merged = " ".join(words[: config.max_extra_words + len(query.split())])

    tail_words = config.contextual_tail.split()
    merged_lower = merged.lower()
    for tw in tail_words:
        if tw not in merged_lower:
            merged = f"{merged} {tw}"
    return merged.strip()


class QueryExpander:
    """OO wrapper used by retrieval strategy B."""

    def __init__(
        self,
        config: Optional[QueryExpansionConfig] = None,
        generative_hook: Optional[Callable[[str], str]] = None,
    ):
        self.config = config or default_expansion_config()
        self.generative_hook = generative_hook

    def expand(self, query: str) -> str:
        return expand_query(query, self.config, self.generative_hook)
