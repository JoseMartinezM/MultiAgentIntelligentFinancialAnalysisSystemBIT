import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    """
    Central configuration manager for the Multi-Agent Financial Analysis System.
    Handles API keys, model settings, and system-wide parameters.
    """
    
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-api-key")
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "your-tavily-api-key")
    NEWS_API_KEY = os.getenv("NEWS_API_KEY", "your-newsapi-key")
    ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY", "your-alpha-vantage-key")
    NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
    
    LLM_MODEL = "gpt-4-turbo-preview"
    EMBEDDING_MODEL = "text-embedding-3-small"
    TEMPERATURE = 0.1
    MAX_TOKENS = 4096
    
    CHROMA_PERSIST_DIR = "./data/chroma_db"
    KNOWLEDGE_BASE_DIR = "./data/knowledge_base"
    OUTPUT_DIR = "./outputs"
    CACHE_DIR = "./data/cache"
    
    MAX_RETRIES = 3
    TIMEOUT = 30
    RATE_LIMIT_DELAY = 1.0
    
    MEMORY_WINDOW_SIZE = 10
    LONG_TERM_MEMORY_THRESHOLD = 0.7
    MEMORY_COMPRESSION_RATIO = 0.3
    
    @classmethod
    def validate(cls):
        """Validates that all required configuration is present."""
        required = ["OPENAI_API_KEY"]
        missing = [key for key in required if not getattr(cls, key) or getattr(cls, key).startswith("your-")]
        if missing:
            print(f"Warning: Missing or placeholder API keys: {missing}")
            print("Some features may not work. Set these in your .env file.")
        return len(missing) == 0