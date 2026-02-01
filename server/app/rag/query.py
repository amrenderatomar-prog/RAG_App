import os
import json
import hashlib
from datetime import datetime
from typing import List, Dict, Optional
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain.schema import Document

# Load environment variables
load_dotenv()

QUERY_CACHE_FILE = "query_cache.json"
QUERY_HISTORY_FILE = "query_history.json"

def load_cache() -> Dict:
    """Load query cache from file"""
    if os.path.exists(QUERY_CACHE_FILE):
        with open(QUERY_CACHE_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_cache(cache: Dict):
    """Save query cache to file"""
    with open(QUERY_CACHE_FILE, 'w', encoding='utf-8') as f:
        json.dump(cache, f, indent=2, ensure_ascii=False)

def get_cache_key(question: str) -> str:
    """Generate cache key from question"""
    return hashlib.md5(question.lower().strip().encode()).hexdigest()

def load_history() -> List[Dict]:
    """Load query history from file"""
    if os.path.exists(QUERY_HISTORY_FILE):
        with open(QUERY_HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_to_history(query_data: Dict):
    """Save query to history"""
    history = load_history()
    history.insert(0, query_data)  # Add to beginning
    # Keep only last 100 queries
    history = history[:100]
    with open(QUERY_HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

def calculate_confidence_score(retrieved_docs: List[Document]) -> float:
    """Calculate confidence score based on document similarity"""
    if not retrieved_docs:
        return 0.0
    
    # Simple heuristic: more retrieved docs with content = higher confidence
    avg_length = sum(len(doc.page_content) for doc in retrieved_docs) / len(retrieved_docs)
    
    # Normalize to 0-1 scale (assuming 500 chars is high confidence)
    score = min(avg_length / 500, 1.0)
    return round(score * 100, 2)  # Convert to percentage

def ask_question(
    question: str,
    use_cache: bool = True,
    max_sources: int = 5,
    temperature: float = 0.3
) -> Dict:
    """Ask question with caching, confidence scores, and source citations"""
    
    start_time = datetime.now()
    
    # Check cache first
    if use_cache:
        cache = load_cache()
        cache_key = get_cache_key(question)
        if cache_key in cache:
            cached_result = cache[cache_key]
            cached_result["cached"] = True
            cached_result["response_time_ms"] = 0
            print("⚡ Returning cached result")
            return cached_result
    
    # 1. Load embeddings
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004"
    )
    
    # 2. Load FAISS index
    if not os.path.exists("faiss_index"):
        raise FileNotFoundError("No documents have been ingested yet. Please upload and ingest documents first.")
    
    try:
        vector_db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
    except TypeError:
        # Fallback for older FAISS versions
        vector_db = FAISS.load_local("faiss_index", embeddings)
    
    # 3. Create retriever with configurable sources
    retriever = vector_db.as_retriever(
        search_kwargs={"k": max_sources},
        search_type="mmr"  # Maximum Marginal Relevance for diversity and speed
    )
    
    # 4. Retrieve relevant documents
    retrieved_docs = retriever.invoke(question)
    
    # 5. Calculate confidence score
    confidence = calculate_confidence_score(retrieved_docs)
    
    # 6. Extract source citations with metadata
    sources = []
    for i, doc in enumerate(retrieved_docs, 1):
        sources.append({
            "source_id": i,
            "file": doc.metadata.get("source_file", "Unknown"),
            "file_type": doc.metadata.get("file_type", "Unknown"),
            "page": doc.metadata.get("page", "N/A"),
            "preview": doc.page_content[:150] + "..." if len(doc.page_content) > 150 else doc.page_content
        })
    
    # 7. Create LLM with configurable temperature
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=temperature
    )
    
    # 8. Enhanced prompt template with citations
    template = """You are an intelligent document assistant. Answer the question based ONLY on the provided context.

IMPORTANT INSTRUCTIONS:
- Provide accurate, detailed answers
- If the context doesn't contain the answer, say "I don't have enough information to answer this question."
- Reference specific sources when possible (e.g., "According to document X...")
- Be concise but comprehensive

Context from {num_sources} sources:
{context}

Question: {question}

Detailed Answer:"""
    
    prompt = ChatPromptTemplate.from_template(template)
    
    # 9. Create RAG chain using LCEL (LangChain Expression Language)
    def format_docs(docs):
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source_file", "Unknown")
            formatted.append(f"[Source {i}: {source}]\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)
    
    rag_chain = (
        {
            "context": lambda x: format_docs(retriever.invoke(x)),
            "question": RunnablePassthrough(),
            "num_sources": lambda x: len(retrieved_docs)
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    # 10. Get answer
    answer = rag_chain.invoke(question)
    
    # Calculate response time
    response_time = (datetime.now() - start_time).total_seconds() * 1000  # in milliseconds
    
    # 11. Prepare result
    result = {
        "question": question,
        "answer": answer,
        "confidence_score": confidence,
        "sources": sources,
        "num_sources_used": len(sources),
        "response_time_ms": round(response_time, 2),
        "timestamp": datetime.now().isoformat(),
        "cached": False,
        "model": "gemini-2.5-flash",
        "temperature": temperature
    }
    
    # 12. Cache the result
    if use_cache:
        cache = load_cache()
        cache_key = get_cache_key(question)
        cache[cache_key] = result.copy()
        save_cache(cache)
    
    # 13. Save to history
    save_to_history(result)
    
    print(f"✅ Answer generated in {response_time:.2f}ms with {confidence}% confidence")
    
    return result

def get_query_history(limit: int = 10) -> Dict:
    """Get query history with analytics"""
    history = load_history()
    return {
        "total_queries": len(history),
        "queries": history[:limit]
    }

def clear_cache() -> Dict:
    """Clear the query cache"""
    if os.path.exists(QUERY_CACHE_FILE):
        os.remove(QUERY_CACHE_FILE)
    return {
        "status": "success",
        "message": "Cache cleared successfully",
        "timestamp": datetime.now().isoformat()
    }