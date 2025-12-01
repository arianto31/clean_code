"""Pydantic models for API requests and responses."""

from pydantic import BaseModel


class QuestionRequest(BaseModel):
    """Request model for asking a question."""

    question: str


class QuestionResponse(BaseModel):
    """Response model for question answers."""

    question: str
    answer: str
    context_used: list
    latency_sec: float


class DocumentRequest(BaseModel):
    """Request model for adding a document."""

    text: str


class DocumentResponse(BaseModel):
    """Response model for document addition."""

    id: int
    status: str


class StatusResponse(BaseModel):
    """Response model for service status."""

    qdrant_ready: bool
    in_memory_docs_count: int
    graph_ready: bool

