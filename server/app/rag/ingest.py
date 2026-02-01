import os
import json
from datetime import datetime
from typing import List, Dict
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader, CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.schema import Document

# Load environment variables
load_dotenv()

METADATA_FILE = "document_metadata.json"

def load_metadata() -> Dict:
    """Load document metadata from JSON file"""
    if os.path.exists(METADATA_FILE):
        with open(METADATA_FILE, 'r') as f:
            return json.load(f)
    return {"documents": {}, "last_updated": None, "total_chunks": 0}

def save_metadata(metadata: Dict):
    """Save document metadata to JSON file"""
    metadata["last_updated"] = datetime.now().isoformat()
    with open(METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=2)

def get_loader_for_file(file_path: str):
    """Return appropriate loader based on file extension"""
    ext = os.path.splitext(file_path)[1].lower()
    loaders = {
        ".pdf": PyPDFLoader,
        ".docx": Docx2txtLoader,
        ".txt": TextLoader,
        ".csv": CSVLoader
    }
    
    loader_class = loaders.get(ext)
    if not loader_class:
        raise ValueError(f"Unsupported file type: {ext}")
    
    return loader_class(file_path)

def ingest_documents():
    """Ingest multiple document formats with metadata tracking"""
    if not os.path.exists("docs"):
        os.makedirs("docs")
    
    documents = []
    metadata = load_metadata()
    
    supported_extensions = [".pdf", ".docx", ".txt", ".csv"]
    files_processed = []
    
    # Load all supported files from the 'docs' directory
    for file in os.listdir("docs"):
        file_path = os.path.join("docs", file)
        if not os.path.isfile(file_path):
            continue
            
        ext = os.path.splitext(file)[1].lower()
        if ext in supported_extensions:
            try:
                loader = get_loader_for_file(file_path)
                loaded_docs = loader.load()
                
                # Add metadata to each document
                for doc in loaded_docs:
                    doc.metadata.update({
                        "source_file": file,
                        "file_type": ext[1:],  # Remove the dot
                        "ingested_at": datetime.now().isoformat(),
                        "file_size_kb": round(os.path.getsize(file_path) / 1024, 2)
                    })
                
                documents.extend(loaded_docs)
                files_processed.append(file)
                
                # Update metadata
                metadata["documents"][file] = {
                    "filename": file,
                    "file_type": ext[1:],
                    "ingested_at": datetime.now().isoformat(),
                    "size_kb": round(os.path.getsize(file_path) / 1024, 2),
                    "pages": len(loaded_docs)
                }
            except Exception as e:
                print(f"Error loading {file}: {str(e)}")
                continue
    
    if not documents:
        return {
            "status": "error",
            "message": "No supported documents found in 'docs' directory",
            "supported_formats": [".pdf", ".docx", ".txt", ".csv"]
        }
    
    # Chunk the documents with optimized settings
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,  # Increased from 800 for fewer chunks
        chunk_overlap=150,  # Reduced overlap
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Created {len(chunks)} chunks from {len(documents)} pages across {len(files_processed)} files.")
    
    # Create embeddings using Google Gemini API
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004"
    )
    
    # Create a FAISS vector store with hybrid search capabilities
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local("faiss_index")
    print("FAISS index saved locally as 'faiss_index'.")
    
    # Update and save metadata
    metadata["total_chunks"] = len(chunks)
    metadata["total_files"] = len(files_processed)
    save_metadata(metadata)
    
    return {
        "status": "success",
        "message": "Documents ingested successfully",
        "total_files": len(files_processed),
        "total_pages": len(documents),
        "total_chunks": len(chunks),
        "files_processed": files_processed,
        "supported_formats": [".pdf", ".docx", ".txt", ".csv"],
        "ingested_at": datetime.now().isoformat()
    }

def get_document_list():
    """Get list of all ingested documents with metadata"""
    metadata = load_metadata()
    return {
        "total_documents": len(metadata.get("documents", {})),
        "total_chunks": metadata.get("total_chunks", 0),
        "last_updated": metadata.get("last_updated"),
        "documents": list(metadata.get("documents", {}).values())
    }

def delete_document(filename: str):
    """Delete a specific document and re-index"""
    file_path = os.path.join("docs", filename)
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Document '{filename}' not found")
    
    # Delete the file
    os.remove(file_path)
    
    # Update metadata
    metadata = load_metadata()
    if filename in metadata["documents"]:
        del metadata["documents"][filename]
        save_metadata(metadata)
    
    # Re-ingest remaining documents
    if os.listdir("docs"):
        result = ingest_documents()
        result["deleted_file"] = filename
        return result
    else:
        # No documents left, clear the index
        if os.path.exists("faiss_index"):
            import shutil
            shutil.rmtree("faiss_index")
        return {
            "status": "success",
            "message": "All documents deleted",
            "deleted_file": filename
        }