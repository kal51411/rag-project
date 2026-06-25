# Advanced RAG Pipeline

A production-grade Advanced RAG (Retrieval-Augmented Generation) pipeline using LangChain, Google Gemini, and Chroma DB. Built as a portfolio project showcasing modern, industry-standard RAG techniques.

## Features

- **Hybrid Search**: Combines semantic search (Chroma) and keyword search (BM25) using Reciprocal Rank Fusion (RRF).
- **HyDE (Hypothetical Document Embeddings)**: Expands the user query by generating a hypothetical answer to improve retrieval accuracy.
- **Multi-Query Retrieval**: Decomposes the original query into 3 distinct sub-queries, retrieving and deduplicating documents for each.
- **Contextual Compression**: Re-ranks the retrieved documents using the highly-advanced **Cohere Cross-Encoder Reranker** (used by industry leaders) to pick the most relevant chunks before passing to the LLM.
- **Structured Outputs**: Uses LangChain's `.with_structured_output()` to guarantee the LLM returns a structured Pydantic object containing the answer, sources, and a confidence score.
- **Multiple Document Types**: Out-of-the-box support for PDF, Markdown, and TXT files.

## Tech Stack
- **Framework**: LangChain, FastAPI
- **LLM & Embeddings**: Google Gemini (`gemini-2.0-flash`, `text-embedding-004`)
- **Vector Store**: Chroma DB (Persistent)
- **Reranker**: Cohere (`rerank-english-v3.0`)
- **Dependency Management**: `uv`

## Setup Instructions

1. **Install dependencies using `uv`:**
   ```bash
   uv sync
   ```

2. **Environment Variables:**
   Copy `.env.example` to `.env` and add your API keys:
   ```bash
   cp .env.example .env
   ```
   *Required Keys:* `GEMINI_API_KEY`, `COHERE_API_KEY`

3. **Add Documents:**
   Place any PDF, TXT, or Markdown files inside the `./data` directory.

## Usage

### Command Line Interface (CLI)
You can easily ingest documents and run queries directly from the terminal.

**Ingest Documents:**
```bash
uv run python cli.py --ingest ./data
```

**Query the Pipeline:**
```bash
uv run python cli.py --query "What is the main topic of the documents?"
```

### FastAPI Backend
You can run the pipeline as a REST API.

**Start the server:**
```bash
uv run uvicorn main:app --reload
```

**Access the Docs:**
Navigate to `http://localhost:8000/docs` in your browser to interact with the API endpoints.

## Architecture

1. **`core/`**: Pydantic schemas and environment configuration.
2. **`retrieval/`**: Initialization of models and the advanced retriever composition (Hybrid -> Multi-Query -> Cohere Rerank).
3. **`pipeline/`**: The document ingestion logic and the LCEL (LangChain Expression Language) QA chain.
4. **Entry Points**: `cli.py` and `main.py` (FastAPI).
