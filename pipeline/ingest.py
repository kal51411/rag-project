import os
import pickle
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, UnstructuredMarkdownLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever

from core.config import settings
from retrieval.base import get_vectorstore

def load_documents(directory_path: str) -> List[Document]:
    """Load PDF, Markdown, and Text documents from a directory."""
    documents = []
    if not os.path.exists(directory_path):
        os.makedirs(directory_path, exist_ok=True)
        return documents

    for filename in os.listdir(directory_path):
        filepath = os.path.join(directory_path, filename)
        if filename.endswith(".pdf"):
            loader = PyPDFLoader(filepath)
            documents.extend(loader.load())
        elif filename.endswith(".md"):
            loader = UnstructuredMarkdownLoader(filepath)
            documents.extend(loader.load())
        elif filename.endswith(".txt"):
            loader = TextLoader(filepath)
            documents.extend(loader.load())
    return documents

def get_text_splitter() -> RecursiveCharacterTextSplitter:
    """Return configured text splitter."""
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP
    )

def ingest_pipeline(directory_path: str = "./data") -> None:
    """Full ingestion pipeline: load, chunk, embed, and index."""
    print(f"Loading documents from {directory_path}...")
    docs = load_documents(directory_path)
    if not docs:
        print("No documents found to ingest.")
        return

    print(f"Loaded {len(docs)} document(s). Chunking...")
    splitter = get_text_splitter()
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunk(s).")

    # Ingest into Chroma (Semantic Search)
    print("Ingesting into Chroma vector store...")
    vectorstore = get_vectorstore()
    vectorstore.add_documents(chunks)

    # Ingest into BM25 (Keyword Search)
    print("Building BM25 Index...")
    bm25_retriever = BM25Retriever.from_documents(chunks)
    
    # Save BM25 retriever to disk
    bm25_path = os.path.join(settings.CHROMA_PERSIST_DIRECTORY, "bm25.pkl")
    os.makedirs(settings.CHROMA_PERSIST_DIRECTORY, exist_ok=True)
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25_retriever, f)
        
    print("Ingestion complete!")
