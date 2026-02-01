from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime

from app.schemas.query import QueryRequest, QueryResponse
from app.rag.ingest import ingest_documents
from app.rag.query import ask_question

app = FastAPI(
    title="🚀 Advanced RAG System",
    description="Intelligent Document Q&A System",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", tags=["Info"])
def root():
    return {
        "message": "🚀 Advanced RAG System - Powered by AI",
        "version": "2.0.0",
        "features": [
            "Multi-format support (PDF, DOCX, TXT, CSV)",
            "Smart caching for faster responses",
            "Confidence scores & source citations"
        ],
        "endpoints": {
            "ingest": "/ingest - Process documents from 'docs' folder",
            "query": "/query - Ask questions about your documents"
        },
        "instructions": [
            "1. Put your PDF/DOCX/TXT/CSV files in the 'docs' folder",
            "2. Call POST /ingest to process them",
            "3. Call POST /query to ask questions"
        ]
    }

# ============ Ingest Endpoint ============

@app.post("/ingest", tags=["Ingest"])
def ingest_documents_endpoint():
    """Process all documents from 'docs' folder and create vector embeddings"""
    try:
        result = ingest_documents()
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# ============ Query Endpoint ============

@app.post("/query", response_model=QueryResponse, tags=["Query"])
def query_documents(data: QueryRequest):
    """Ask questions about your documents with confidence scores & citations"""
    try:
        result = ask_question(
            question=data.question,
            use_cache=data.use_cache,
            max_sources=data.max_sources,
            temperature=data.temperature
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
