import os
import pickle
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.retrievers import BaseRetriever

from core.schema import RAGResponse
from core.config import settings
from retrieval.base import get_llm, get_vectorstore
from retrieval.advanced import build_advanced_pipeline

def load_bm25_retriever() -> BaseRetriever:
    """Load the persisted BM25 retriever."""
    bm25_path = os.path.join(settings.CHROMA_PERSIST_DIRECTORY, "bm25.pkl")
    if not os.path.exists(bm25_path):
        raise FileNotFoundError(f"BM25 index not found at {bm25_path}. Please run ingestion first.")
    with open(bm25_path, "rb") as f:
        return pickle.load(f)

def get_qa_chain():
    """Constructs the LCEL Advanced RAG Chain."""
    # 1. Setup Retrievers
    vectorstore = get_vectorstore()
    semantic_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    bm25_retriever = load_bm25_retriever()
    
    # 2. Build Advanced Retrieval Pipeline
    retriever_pipeline = build_advanced_pipeline(semantic_retriever, bm25_retriever)
    
    # 3. Setup LLM with Structured Output
    llm = get_llm()
    structured_llm = llm.with_structured_output(RAGResponse)
    
    # 4. Setup Prompt Template
    system_prompt = """You are an expert AI assistant. Use the provided context to answer the user's question.
    If you don't know the answer, just say that you don't know. 
    Always cite the sources you used to form your answer.
    
    Context:
    {context}
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])
    
    # Format docs helper
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
        
    # Format sources helper
    def get_sources(docs):
        return [doc.metadata.get("source", "Unknown") for doc in docs]
    
    # 5. Build LCEL Chain
    # We use RunnableParallel to pass both the formatted context and original question to the prompt
    retrieval_step = {
        "context": retriever_pipeline | format_docs,
        "question": RunnablePassthrough()
    }
    
    rag_chain = retrieval_step | prompt | structured_llm
    
    return rag_chain, retriever_pipeline
