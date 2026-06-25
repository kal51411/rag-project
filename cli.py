import argparse
import json
from pipeline.ingest import ingest_pipeline
from pipeline.qa_chain import get_qa_chain

def main():
    parser = argparse.ArgumentParser(description="Advanced RAG CLI")
    parser.add_argument("--ingest", type=str, help="Directory path to ingest documents from (e.g., ./data)", metavar="PATH")
    parser.add_argument("--query", type=str, help="Query the RAG pipeline", metavar="QUESTION")

    args = parser.parse_args()

    if args.ingest:
        print(f"Starting ingestion from: {args.ingest}")
        ingest_pipeline(args.ingest)
    
    elif args.query:
        print(f"Querying: '{args.query}'\n")
        try:
            rag_chain, retriever = get_qa_chain()
            
            # Use the chain
            response = rag_chain.invoke(args.query)
            
            # Since the model returns a Pydantic object, we can dump it as JSON or print fields
            print("\n--- RAG Response ---")
            print(f"Answer: {response.answer}")
            print(f"Confidence: {response.confidence_score}")
            print(f"Sources: {', '.join(response.sources) if response.sources else 'None'}")
            
        except Exception as e:
            print(f"Error querying the pipeline: {e}")
            print("Make sure you have ingested documents first and API keys are set in .env.")
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
