import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv()

class Settings(BaseSettings):
    """Application settings with validation"""
    
    # API Keys
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    
    # Application Settings
    APP_NAME: str = "Advanced RAG System"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = os.getenv("DEBUG", "False").lower() == "true"
    
    # Document Processing
    MAX_CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 200
    MAX_FILE_SIZE_MB: int = 50
    
    # Embedding & LLM
    EMBEDDING_MODEL: str = "models/text-embedding-004"
    LLM_MODEL: str = "gemini-2.5-flash"
    DEFAULT_TEMPERATURE: float = 0.3
    
    # Vector Store
    FAISS_INDEX_PATH: str = "faiss_index"
    DOCS_DIRECTORY: str = "docs"
    
    # Caching
    ENABLE_QUERY_CACHE: bool = True
    MAX_CACHE_SIZE: int = 1000
    
    # Analytics
    MAX_QUERY_HISTORY: int = 100
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()

# Validate critical settings
if not settings.GOOGLE_API_KEY and not settings.GEMINI_API_KEY:
    print("WARNING: GOOGLE_API_KEY not set in environment variables")