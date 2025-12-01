"""Embedding service for generating text embeddings."""

import random
from typing import List


class EmbeddingService:
    """Service for generating embeddings from text.
    
    This service provides a deterministic embedding generation mechanism
    for demonstration purposes. In production, this would use a real
    embedding model.
    """

    def __init__(self, vector_size: int = 128):
        """Initialize the embedding service.
        
        Args:
            vector_size: The dimension of the embedding vectors.
        """
        self.vector_size = vector_size

    def embed(self, text: str) -> List[float]:
        """Generate an embedding vector for the given text.
        
        Args:
            text: The input text to embed.
            
        Returns:
            A list of floats representing the embedding vector.
        """
        # Seed based on input so it's "deterministic"
        random.seed(abs(hash(text)) % 10000)
        return [random.random() for _ in range(self.vector_size)]

