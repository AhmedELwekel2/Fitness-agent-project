"""
Embedding generation using sentence-transformers
"""
import torch
from sentence_transformers import SentenceTransformer
import os
from typing import List
from config.config import Config


class EmbeddingGenerator:
    """Generate and manage embeddings for text data"""
    
    def __init__(self, model_name: str = None):
        """
        Initialize embedding generator
        
        Args:
            model_name: Name of sentence-transformers model
        """
        if model_name is None:
            model_name = Config.EMBEDDING_MODEL
        
        print(f"Loading embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print("✓ Model loaded")
    
    def generate_embeddings(self, 
                          texts: List[str], 
                          batch_size: int = None,
                          show_progress: bool = True) -> torch.Tensor:
        """
        Generate embeddings for a list of texts
        
        Args:
            texts: List of text strings
            batch_size: Batch size for encoding
            show_progress: Show progress bar
            
        Returns:
            Tensor of embeddings
        """
        if batch_size is None:
            batch_size = Config.BATCH_SIZE
        
        print(f"Generating embeddings for {len(texts)} texts...")
        
        embeddings = self.model.encode(
            texts,
            convert_to_tensor=True,
            show_progress_bar=show_progress,
            batch_size=batch_size
        )
        
        print(f"✓ Generated embeddings with shape: {embeddings.shape}")
        
        return embeddings
    
    def embed_query(self, query: str) -> torch.Tensor:
        """
        Generate embedding for a single query
        
        Args:
            query: Query string
            
        Returns:
            Query embedding tensor
        """
        return self.model.encode([query], convert_to_tensor=True)
    
    def save_embeddings(self, embeddings: torch.Tensor, path: str):
        """
        Save embeddings to disk
        
        Args:
            embeddings: Embedding tensor
            path: Save path
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(embeddings, path)
        print(f"✓ Saved embeddings to {path}")
    
    def load_embeddings(self, path: str) -> torch.Tensor:
        """
        Load embeddings from disk
        
        Args:
            path: Path to embeddings file
            
        Returns:
            Embedding tensor
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Embeddings file not found: {path}")
        
        embeddings = torch.load(path, map_location=torch.device("cpu"))
        print(f"✓ Loaded embeddings from {path}")
        print(f"  Shape: {embeddings.shape}")
        
        return embeddings


if __name__ == "__main__":
    # Test embedding generator
    generator = EmbeddingGenerator()
    
    # Test texts
    test_texts = [
        "Push ups chest exercise bodyweight beginner",
        "Squats legs exercise bodyweight intermediate",
        "Deadlift back exercise barbell advanced"
    ]
    
    # Generate embeddings
    embeddings = generator.generate_embeddings(test_texts, show_progress=False)
    print(f"\nGenerated embeddings shape: {embeddings.shape}")
    
    # Test query embedding
    query = "upper body exercises"
    query_emb = generator.embed_query(query)
    print(f"Query embedding shape: {query_emb.shape}")
    
    # Test save/load
    test_path = "/tmp/test_embeddings.pt"
    generator.save_embeddings(embeddings, test_path)
    loaded = generator.load_embeddings(test_path)
    print(f"Loaded embeddings match: {torch.allclose(embeddings, loaded)}")
