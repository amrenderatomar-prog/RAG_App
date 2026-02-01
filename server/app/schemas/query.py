from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class QueryRequest(BaseModel):
    question: str = Field(..., description="The question to ask about the documents", min_length=3)
    use_cache: bool = Field(default=True, description="Whether to use cached responses for faster results")
    max_sources: int = Field(default=5, ge=1, le=10, description="Maximum number of source documents to retrieve")
    temperature: float = Field(default=0.3, ge=0.0, le=1.0, description="LLM temperature for response generation")
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What are the main topics discussed in the documents?",
                "use_cache": True,
                "max_sources": 5,
                "temperature": 0.3
            }
        }

class SourceCitation(BaseModel):
    source_id: int
    file: str
    file_type: str
    page: Any  # Can be int or str ("N/A")
    preview: str

class QueryResponse(BaseModel):
    question: str
    answer: str
    confidence_score: float = Field(..., ge=0, le=100, description="Confidence score (0-100)")
    sources: List[SourceCitation]
    num_sources_used: int
    response_time_ms: float
    timestamp: str
    cached: bool
    model: str
    temperature: float
    
    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is RAG?",
                "answer": "RAG stands for Retrieval-Augmented Generation...",
                "confidence_score": 85.5,
                "sources": [
                    {
                        "source_id": 1,
                        "file": "document.pdf",
                        "file_type": "pdf",
                        "page": 3,
                        "preview": "RAG is a technique that combines..."
                    }
                ],
                "num_sources_used": 3,
                "response_time_ms": 1234.56,
                "timestamp": "2026-02-01T12:00:00",
                "cached": False,
                "model": "gemini-2.5-flash",
                "temperature": 0.3
            }
        }

class AnalyticsResponse(BaseModel):
    total_queries: int
    cached_queries: int
    cache_hit_rate: float
    total_documents: int
    total_chunks: int
    avg_confidence_score: float
    popular_topics: List[str]
