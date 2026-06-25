from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel

from core.schema import RAGResponse, QueryRequest, IngestRequest
from pipeline.ingest import ingest_pipeline
from pipeline.qa_chain import get_qa_chain

app = FastAPI(
    title="Advanced RAG API",
    description="A production-grade RAG pipeline using LangChain, Google Gemini, and Cohere Reranker.",
    version="1.0.0"
)

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/ingest")
def trigger_ingestion(request: IngestRequest, background_tasks: BackgroundTasks):
    """Trigger background ingestion of documents from the specified directory."""
    background_tasks.add_task(ingest_pipeline, request.directory_path)
    return {"message": f"Ingestion started in the background for directory: {request.directory_path}"}

@app.post("/query", response_model=RAGResponse)
def execute_query(request: QueryRequest):
    """Execute the RAG pipeline for the given query and return a structured response."""
    try:
        rag_chain, _ = get_qa_chain()
        response = rag_chain.invoke(request.query)
        return response
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
