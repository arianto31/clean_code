"""API routes for the RAG service."""

import time
from fastapi import APIRouter, HTTPException

from api.models import (
    QuestionRequest,
    QuestionResponse,
    DocumentRequest,
    DocumentResponse,
    StatusResponse
)
from services.rag_workflow import RagWorkflow
from services.embedding_service import EmbeddingService
from services.document_store import DocumentStore, QdrantStore


class RagController:
    """Controller for handling RAG-related API requests.
    
    This class encapsulates the HTTP request handling logic and
    delegates business logic to the appropriate services.
    """

    def __init__(
        self,
        rag_workflow: RagWorkflow,
        embedding_service: EmbeddingService,
        document_store: DocumentStore
    ):
        """Initialize the controller with required services.
        
        Args:
            rag_workflow: The RAG workflow instance.
            embedding_service: The embedding service instance.
            document_store: The document store instance.
        """
        self.rag_workflow = rag_workflow
        self.embedding_service = embedding_service
        self.document_store = document_store
        self._next_document_id = 0

    def ask_question(self, request: QuestionRequest) -> QuestionResponse:
        """Handle a question request.
        
        Args:
            request: The question request.
            
        Returns:
            The response containing the answer and context.
            
        Raises:
            HTTPException: If an error occurs during processing.
        """
        start = time.time()
        try:
            result = self.rag_workflow.invoke(request.question)
            return QuestionResponse(
                question=request.question,
                answer=result["answer"],
                context_used=result.get("context", []),
                latency_sec=round(time.time() - start, 3)
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

    def add_document(self, request: DocumentRequest) -> DocumentResponse:
        """Handle a document addition request.
        
        Args:
            request: The document request.
            
        Returns:
            The response confirming document addition.
            
        Raises:
            HTTPException: If an error occurs during processing.
        """
        try:
            embedding = self.embedding_service.embed(request.text)
            doc_id = self._next_document_id
            self._next_document_id += 1

            self.document_store.add_document(doc_id, request.text, embedding)

            return DocumentResponse(id=doc_id, status="added")
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e)) from e

    def get_status(self) -> StatusResponse:
        """Get the current status of the service.
        
        Returns:
            The status response containing service information.
        """
        is_qdrant = isinstance(self.document_store, QdrantStore)
        # In-memory count is only relevant when not using Qdrant
        # This matches the original behavior where docs_memory length was used
        in_memory_count = 0 if is_qdrant else self.document_store.get_document_count()
        return StatusResponse(
            qdrant_ready=is_qdrant,
            in_memory_docs_count=in_memory_count,
            graph_ready=self.rag_workflow is not None
        )


def create_router(controller: RagController) -> APIRouter:
    """Create and configure the FastAPI router.
    
    Args:
        controller: The RAG controller instance.
        
    Returns:
        Configured FastAPI router.
    """
    router = APIRouter()

    @router.post("/ask", response_model=QuestionResponse)
    def ask_question(request: QuestionRequest):
        """Endpoint to ask a question and get an answer."""
        return controller.ask_question(request)

    @router.post("/add", response_model=DocumentResponse)
    def add_document(request: DocumentRequest):
        """Endpoint to add a document to the store."""
        return controller.add_document(request)

    @router.get("/status", response_model=StatusResponse)
    def get_status():
        """Endpoint to get the service status."""
        return controller.get_status()

    return router

