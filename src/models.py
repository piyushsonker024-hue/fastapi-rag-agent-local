"""Structured, internal data models shared across the agent/retrieval/citation layers.

Kept as plain dataclasses (not pydantic) - these never cross a network boundary
themselves (the FastAPI layer has its own pydantic request/response models in
`src/api.py`), so a dependency-free structure is enough and keeps construction cheap
inside the agent's iteration loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


@dataclass
class RetrievedDocument:
    id: str
    content: str
    url: str
    title: str
    relevance: float


@dataclass
class EvidenceEvaluation:
    sufficient: bool
    reason: str
    missing_information: list[str] = field(default_factory=list)
    score: float = 0.0


class ActionType(str, Enum):
    ANSWER_DIRECTLY = "answer_directly"
    SEARCH = "search"
    REWRITE_QUERY = "rewrite_query"
    EVIDENCE_CHECK = "evidence_check"
    GENERATE_ANSWER = "generate_answer"
    VALIDATE_CITATIONS = "validate_citations"
    STOP = "stop"


@dataclass
class AgentAction:
    type: ActionType
    iteration: int
    detail: dict = field(default_factory=dict)


@dataclass
class AgentState:
    original_query: str
    current_query: str
    iteration: int = 0
    retrieved_documents: list[RetrievedDocument] = field(default_factory=list)
    evidence_score: float = 0.0
    evidence_sufficient: bool = False
    answer: str = ""
    citations: list[RetrievedDocument] = field(default_factory=list)
    actions: list[AgentAction] = field(default_factory=list)

    def log(self, action_type: ActionType, **detail) -> None:
        self.actions.append(AgentAction(type=action_type, iteration=self.iteration, detail=detail))


@dataclass
class CitationValidationResult:
    valid: bool
    verified_citations: list[RetrievedDocument]
    invalid_citation_markers: list[str] = field(default_factory=list)
