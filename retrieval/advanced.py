import os
from langchain.retrievers import EnsembleRetriever
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.retrievers import ContextualCompressionRetriever
from langchain_cohere import CohereRerank
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from core.config import settings
from retrieval.base import get_llm

def get_hybrid_retriever(semantic_retriever: BaseRetriever, bm25_retriever: BaseRetriever, weights: list = [0.5, 0.5]) -> BaseRetriever:
    """
    Combine semantic search and BM25 using Reciprocal Rank Fusion (RRF).
    LangChain's EnsembleRetriever implements RRF out-of-the-box.
    """
    return EnsembleRetriever(
        retrievers=[semantic_retriever, bm25_retriever],
        weights=weights
    )

def get_hyde_retriever(base_retriever: BaseRetriever) -> BaseRetriever:
    """
    Setup Hypothetical Document Embeddings (HyDE) retriever.
    This generates a hypothetical document based on the query, and uses it to retrieve.
    """
    llm = get_llm()
    prompt_template = """Please write a passage to answer the question
    Question: {question}
    Passage:"""
    prompt = PromptTemplate.from_template(prompt_template)
    
    # Generate the hypothetical document, then pass it to the base retriever
    hyde_chain = (
        {"question": RunnablePassthrough()} 
        | prompt 
        | llm 
        | StrOutputParser() 
        | base_retriever
    )
    # Wrap in a custom retriever to conform to BaseRetriever interface if needed,
    # or just return the chain. For Langchain, chains can often act as retrievers.
    # However, to be strictly a BaseRetriever, we can return it as-is and invoke it.
    # We will return the runnable chain which acts functionally identical for LCEL.
    return hyde_chain

def get_multi_query_retriever(base_retriever: BaseRetriever) -> MultiQueryRetriever:
    """Setup Multi-Query Retriever to decompose queries."""
    llm = get_llm()
    return MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm
    )

def get_compression_retriever(base_retriever: BaseRetriever) -> ContextualCompressionRetriever:
    """Setup Contextual Compression Retriever with a Cohere Cross-Encoder Reranker."""
    if not settings.COHERE_API_KEY:
        raise ValueError("COHERE_API_KEY is not set.")
    os.environ["COHERE_API_KEY"] = settings.COHERE_API_KEY
    
    compressor = CohereRerank(model="rerank-english-v3.0", top_n=3)
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )

def build_advanced_pipeline(semantic_retriever: BaseRetriever, bm25_retriever: BaseRetriever) -> BaseRetriever:
    """Assemble the complete retrieval pipeline: Hybrid -> Multi-Query -> Reranking."""
    # 1. Hybrid Search (RRF)
    hybrid_retriever = get_hybrid_retriever(semantic_retriever, bm25_retriever)
    
    # 2. Multi-Query Expansion
    multi_query_retriever = get_multi_query_retriever(hybrid_retriever)
    
    # 3. Cross-Encoder Reranking
    compression_retriever = get_compression_retriever(multi_query_retriever)
    
    return compression_retriever
