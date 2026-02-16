"""
Configuration for the Fitness AI Agent
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Application configuration"""
    
    # API Keys
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    
    # Model settings
    MODEL_NAME = "llama-3.3-70b-versatile"
    TEMPERATURE = 0.7
    MAX_TOKENS = 2048
    
    # Groq API settings
    GROQ_API_BASE = "https://api.groq.com/openai/v1"
    
    # Embedding settings
    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    EMBEDDING_DIM = 384  # Dimension for all-MiniLM-L6-v2
    
    # Vector search settings
    TOP_K_RESULTS = 5
    SIMILARITY_THRESHOLD = 0.7
    
    # Dataset paths
    DATA_DIR = "./data"
    WORKOUT_DATA_PATH = os.path.join(DATA_DIR, "megaGymDataset.csv")
    NUTRITION_DATA_PATH = os.path.join(DATA_DIR, "nutrition.csv")
    
    # Embeddings paths
    EMBEDDINGS_DIR = os.path.join(DATA_DIR, "embeddings")
    WORKOUT_EMBEDDINGS_PATH = os.path.join(EMBEDDINGS_DIR, "workout_embeddings.pt")
    NUTRITION_EMBEDDINGS_PATH = os.path.join(EMBEDDINGS_DIR, "nutrition_embeddings.pt")
    
    # FAISS indices paths
    FAISS_DIR = os.path.join(DATA_DIR, "faiss_indices")
    WORKOUT_INDEX_PATH = os.path.join(FAISS_DIR, "workout.index")
    NUTRITION_INDEX_PATH = os.path.join(FAISS_DIR, "nutrition.index")
    
    # Data processing
    BATCH_SIZE = 64
    
    # Agent settings
    ENABLE_NUTRITION = False  # Set to True if nutrition dataset is available


# Create directories if they don't exist
os.makedirs(Config.EMBEDDINGS_DIR, exist_ok=True)
os.makedirs(Config.FAISS_DIR, exist_ok=True)
