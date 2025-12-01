"""Document store interface and implementations for document storage and retrieval."""

from abc import ABC, abstractmethod
from typing import List, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance


class DocumentStore(ABC):
    """Abstract interface for document storage and retrieval operations."""

    @abstractmethod
    def add_document(self, document_id: int, text: str, embedding: List[float]) -> None:
        """Add a document to the store.
        
        Args:
            document_id: Unique identifier for the document.
            text: The document text content.
            embedding: The embedding vector for the document.
        """
        pass

    @abstractmethod
    def search(self, query_embedding: List[float], query_text: Optional[str] = None, limit: int = 2) -> List[str]:
        """Search for documents similar to the query embedding.
        
        Args:
            query_embedding: The embedding vector to search with.
            query_text: Optional query text for text-based search (useful for fallback stores).
            limit: Maximum number of results to return.
            
        Returns:
            A list of document texts matching the query.
        """
        pass

    @abstractmethod
    def get_document_count(self) -> int:
        """Get the total number of documents in the store.
        
        Returns:
            The number of documents stored.
        """
        pass


class QdrantStore(DocumentStore):
    """Qdrant-based document store implementation."""

    def __init__(self, collection_name: str = "demo_collection", url: str = "http://localhost:6333"):
        """Initialize the Qdrant store.
        
        Args:
            collection_name: Name of the Qdrant collection.
            url: URL of the Qdrant server.
        """
        self.client = QdrantClient(url)
        self.collection_name = collection_name
        self._initialize_collection()

    def _initialize_collection(self) -> None:
        """Create or recreate the collection with proper configuration."""
        try:
            self.client.recreate_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=128, distance=Distance.COSINE)
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Qdrant collection: {e}") from e

    def add_document(self, document_id: int, text: str, embedding: List[float]) -> None:
        """Add a document to Qdrant."""
        payload = {"text": text}
        self.client.upsert(
            collection_name=self.collection_name,
            points=[PointStruct(id=document_id, vector=embedding, payload=payload)]
        )

    def search(self, query_embedding: List[float], query_text: Optional[str] = None, limit: int = 2) -> List[str]:
        """Search for documents in Qdrant."""
        # query_text is ignored for Qdrant as it uses vector search
        hits = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=limit
        )
        return [hit.payload["text"] for hit in hits]

    def get_document_count(self) -> int:
        """Get document count from Qdrant."""
        try:
            collection_info = self.client.get_collection(self.collection_name)
            return collection_info.points_count
        except Exception:
            return 0


class InMemoryStore(DocumentStore):
    """In-memory document store implementation for fallback scenarios."""

    def __init__(self):
        """Initialize the in-memory store."""
        self._documents: List[str] = []

    def add_document(self, document_id: int, text: str, embedding: List[float]) -> None:
        """Add a document to the in-memory store."""
        # Note: document_id and embedding are stored for interface consistency
        # but only text is used in in-memory search
        self._documents.append(text)

    def search(self, query_embedding: List[float], query_text: Optional[str] = None, limit: int = 2) -> List[str]:
        """Search for documents using simple text matching.
        
        Note: This uses text matching as a fallback when Qdrant is not available.
        The query_embedding parameter is ignored in favor of query_text matching.
        """
        if not self._documents:
            return []
        
        results = []
        if query_text:
            # Try to find documents containing the query text (case-insensitive)
            query_lower = query_text.lower()
            for doc in self._documents:
                if query_lower in doc.lower():
                    results.append(doc)
                    if len(results) >= limit:
                        break
        
        # If no matches found, return the first document (fallback behavior)
        if not results and self._documents:
            results = [self._documents[0]]
        
        return results

    def get_document_count(self) -> int:
        """Get the number of documents in the in-memory store."""
        return len(self._documents)


def create_document_store(use_qdrant: bool = True) -> DocumentStore:
    """Factory function to create an appropriate document store.
    
    Args:
        use_qdrant: Whether to attempt using Qdrant (falls back to in-memory on failure).
        
    Returns:
        A DocumentStore instance (either QdrantStore or InMemoryStore).
    """
    if use_qdrant:
        try:
            return QdrantStore()
        except Exception as e:
            print(f"⚠️  Qdrant not available. Falling back to in-memory list. Error: {e}")
            return InMemoryStore()
    return InMemoryStore()

