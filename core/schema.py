from typing import List
from pydantic import BaseModel, Field

class RAGResponse(BaseModel):
    """Structured output schema for the RAG pipeline response."""
    answer: str = Field(description="The synthesized answer to the user's query.")
    sources: List[str] = Field(description="List of source document identifiers or URLs used.")
    confidence_score: float = Field(description="Confidence score of the generated answer (0.0 to 1.0).")

class QueryRequest(BaseModel):
    """Schema for incoming API query requests."""
    query: str = Field(description="The question to ask the RAG system.")
    
class IngestRequest(BaseModel):
    """Schema for incoming API ingestion requests."""
    directory_path: str = Field(default="./data", description="Directory containing documents to ingest.")
