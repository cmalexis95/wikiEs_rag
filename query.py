import argparse
from pipeline import RAGPipeline

def main():
    parser = argparse.ArgumentParser(description='Query the RAG model with a question.')
    parser.add_argument('query', type=str, help='The question you want to ask.')
    args = parser.parse_args()

    pipeline = RAGPipeline()
    response = pipeline.query(args.query)
    print("\n--- Augmented Response ---")
    print(response)

if __name__ == "__main__":
    main()
