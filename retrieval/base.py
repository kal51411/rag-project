import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma

from core.config import settings

def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    """Initialize and return the Google Generative AI Embeddings model."""
    if not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set.")
    os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY
    return GoogleGenerativeAIEmbeddings(model=settings.EMBEDDING_MODEL)

def get_llm(temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    """Initialize and return the Google Generative AI Chat model."""
    if not settings.GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set.")
    os.environ["GOOGLE_API_KEY"] = settings.GEMINI_API_KEY
    return ChatGoogleGenerativeAI(model=settings.LLM_MODEL, temperature=temperature)

def get_vectorstore() -> Chroma:
    """Initialize and return the persistent Chroma vector store."""
    embeddings = get_embeddings()
    return Chroma(
        embedding_function=embeddings,
        persist_directory=settings.CHROMA_PERSIST_DIRECTORY
    )
