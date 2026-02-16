"""
Vector search using FAISS for similarity matching
"""
import faiss
import numpy as np
import torch
import pandas as pd
from typing import List, Tuple
from config.config import Config


class VectorSearch:
    """FAISS-based vector similarity search"""
    
    def __init__(self):
        self.workout_index = None
        self.nutrition_index = None
        self.workout_df = None
        self.nutrition_df = None
    
    def create_index(self, embeddings: torch.Tensor, index_type: str = "L2") -> faiss.Index:
        """
        Create FAISS index from embeddings
        
        Args:
            embeddings: Tensor of embeddings
            index_type: Type of index ("L2" or "IP" for inner product)
            
        Returns:
            FAISS index
        """
        # Convert to numpy
        embeddings_np = embeddings.cpu().numpy().astype('float32')
        
        # Get dimension
        dim = embeddings_np.shape[1]
        
        # Create index
        if index_type == "L2":
            index = faiss.IndexFlatL2(dim)
        else:
            index = faiss.IndexFlatIP(dim)
        
        # Add vectors
        index.add(embeddings_np)
        
        print(f"✓ Created FAISS index with {index.ntotal} vectors")
        
        return index
    
    def build_workout_index(self, 
                           embeddings: torch.Tensor, 
                           dataframe: pd.DataFrame):
        """
        Build workout search index
        
        Args:
            embeddings: Workout embeddings
            dataframe: Workout DataFrame
        """
        self.workout_index = self.create_index(embeddings)
        self.workout_df = dataframe
        print("✓ Workout index ready")
    
    def build_nutrition_index(self, 
                             embeddings: torch.Tensor, 
                             dataframe: pd.DataFrame):
        """
        Build nutrition search index
        
        Args:
            embeddings: Nutrition embeddings
            dataframe: Nutrition DataFrame
        """
        self.nutrition_index = self.create_index(embeddings)
        self.nutrition_df = dataframe
        print("✓ Nutrition index ready")
    
    def search_workouts(self, 
                       query_embedding: torch.Tensor, 
                       k: int = None) -> Tuple[pd.DataFrame, List[float]]:
        """
        Search for similar workouts
        
        Args:
            query_embedding: Query embedding tensor
            k: Number of results to return
            
        Returns:
            Tuple of (DataFrame of results, distances)
        """
        if self.workout_index is None:
            raise ValueError("Workout index not initialized")
        
        if k is None:
            k = Config.TOP_K_RESULTS
        
        # Convert to numpy
        query_np = query_embedding.cpu().numpy().astype('float32')
        
        # Search
        distances, indices = self.workout_index.search(query_np, k)
        
        # Get results
        results = self.workout_df.iloc[indices[0]]
        
        return results, distances[0].tolist()
    
    def search_nutrition(self, 
                        query_embedding: torch.Tensor, 
                        k: int = None) -> Tuple[pd.DataFrame, List[float]]:
        """
        Search for similar nutrition items
        
        Args:
            query_embedding: Query embedding tensor
            k: Number of results to return
            
        Returns:
            Tuple of (DataFrame of results, distances)
        """
        if self.nutrition_index is None:
            raise ValueError("Nutrition index not initialized")
        
        if k is None:
            k = Config.TOP_K_RESULTS
        
        # Convert to numpy
        query_np = query_embedding.cpu().numpy().astype('float32')
        
        # Search
        distances, indices = self.nutrition_index.search(query_np, k)
        
        # Get results
        results = self.nutrition_df.iloc[indices[0]]
        
        return results, distances[0].tolist()
    
    def save_index(self, index: faiss.Index, path: str):
        """Save FAISS index to disk"""
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        faiss.write_index(index, path)
        print(f"✓ Saved index to {path}")
    
    def load_index(self, path: str) -> faiss.Index:
        """Load FAISS index from disk"""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Index file not found: {path}")
        
        index = faiss.read_index(path)
        print(f"✓ Loaded index from {path}")
        return index


if __name__ == "__main__":
    # Test vector search
    import sys
    sys.path.append('..')
    
    from tools.embeddings import EmbeddingGenerator
    from tools.data_loader import DataLoader
    
    # Load data
    loader = DataLoader()
    workout_df = loader.load_workout_data()
    texts = loader.create_workout_texts()
    
    # Generate embeddings
    generator = EmbeddingGenerator()
    embeddings = generator.generate_embeddings(texts[:100], show_progress=False)
    
    # Build index
    search = VectorSearch()
    search.build_workout_index(embeddings, workout_df.head(100))
    
    # Test search
    query = "cardio exercises"
    query_emb = generator.embed_query(query)
    results, distances = search.search_workouts(query_emb, k=5)
    
    print(f"\nTop 5 results for '{query}':")
    print(results[['exercise_name', 'muscle_group', 'equipment']])
    print(f"\nDistances: {distances}")
