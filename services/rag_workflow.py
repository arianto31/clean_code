"""RAG workflow implementation using LangGraph."""

from typing import Dict, List, Any
from langgraph.graph import StateGraph, END

from services.embedding_service import EmbeddingService
from services.document_store import DocumentStore


class RagWorkflow:
    """Manages the RAG (Retrieval-Augmented Generation) workflow using LangGraph.
    
    This class encapsulates the retrieval and answer generation logic
    in a structured workflow graph.
    """

    def __init__(self, embedding_service: EmbeddingService, document_store: DocumentStore):
        """Initialize the RAG workflow.
        
        Args:
            embedding_service: Service for generating embeddings.
            document_store: Store for document retrieval.
        """
        self.embedding_service = embedding_service
        self.document_store = document_store
        self._chain = self._build_workflow()

    def _build_workflow(self) -> StateGraph:
        """Build and compile the LangGraph workflow.
        
        Returns:
            The compiled workflow chain.
        """
        workflow = StateGraph(dict)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("answer", self._answer_node)
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "answer")
        workflow.add_edge("answer", END)
        return workflow.compile()

    def _retrieve_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Node that retrieves relevant documents based on the question.
        
        Args:
            state: The current workflow state containing the question.
            
        Returns:
            Updated state with context documents.
        """
        query = state["question"]
        query_embedding = self.embedding_service.embed(query)
        results = self.document_store.search(query_embedding, query_text=query, limit=2)
        state["context"] = results
        return state

    def _answer_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Node that generates an answer based on retrieved context.
        
        Args:
            state: The current workflow state containing context.
            
        Returns:
            Updated state with the generated answer.
        """
        ctx = state.get("context", [])
        if ctx:
            answer = f"I found this: '{ctx[0][:100]}...'"
        else:
            answer = "Sorry, I don't know."
        state["answer"] = answer
        return state

    def invoke(self, question: str) -> Dict[str, Any]:
        """Execute the workflow with the given question.
        
        Args:
            question: The question to answer.
            
        Returns:
            The workflow result containing the answer and context.
        """
        return self._chain.invoke({"question": question})

