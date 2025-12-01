"""Main application entry point for the RAG service.

This module sets up and configures the FastAPI application with
all necessary dependencies and routes.
"""

from fastapi import FastAPI

from services.embedding_service import EmbeddingService
from services.document_store import create_document_store
from services.rag_workflow import RagWorkflow
from api.routes import RagController, create_router


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.
    
    Returns:
        Configured FastAPI application instance.
    """
    app = FastAPI(title="Learning RAG Demo")

    # Initialize services with explicit dependencies
    embedding_service = EmbeddingService(vector_size=128)
    document_store = create_document_store(use_qdrant=True)
    rag_workflow = RagWorkflow(
        embedding_service=embedding_service,
        document_store=document_store
    )

    # Create controller with all dependencies
    controller = RagController(
        rag_workflow=rag_workflow,
        embedding_service=embedding_service,
        document_store=document_store
    )

    # Create and include router
    router = create_router(controller)
    app.include_router(router)

    return app


# Create the app instance
app = create_app()
