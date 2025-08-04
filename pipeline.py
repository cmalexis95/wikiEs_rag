import yaml
from openai import OpenAI

from rag_utils.embedding_tools import get_embeddings
from rag_utils.generation import get_detailed_instruct, build_rag_prompt, generate_answer
from rag_utils.vector_store import VectorStore, load_artifacts

class RAGPipeline:
    def __init__(self, config_path: str = 'config.yaml'):
        self.config = self._load_config(config_path)
        self.embedding_client = OpenAI(
            base_url=self.config['embedding_client']['base_url'],
            api_key=self.config['embedding_client'].get('api_key', 'llamacpp')
        )
        self.generation_client = OpenAI(
            base_url=self.config['generation_client']['base_url'],
            api_key=self.config['generation_client'].get('api_key', 'llamacpp')
        )
        self.vector_store = self._load_vector_store()

    def _load_config(self, config_path: str) -> dict:
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def _load_vector_store(self) -> VectorStore:
        chunks_path = self.config['artifacts']['chunks_path']
        index_path = self.config['artifacts']['index_path']
        return load_artifacts(index_path, chunks_path)

    def query(self, user_query: str) -> str:
        task_description = self.config['rag_settings']['task_description']
        embedding_model_name = self.config['embedding_client']['name']
        generation_model_name = self.config['generation_client']['name']

        # 1. Get detailed instruction for retrieval
        retrieve_query = get_detailed_instruct(task_description, user_query)

        # 2. Get embeddings for the query
        query_vector = get_embeddings(
            client=self.embedding_client,
            input=retrieve_query,
            model=embedding_model_name
        )

        # 3. Retrieve top chunks from the vector store
        retrieved_chunks = self.vector_store.retrieve_top_chunks(query_vector)
        print(f"Retrieved chunks: {retrieved_chunks}")

        # 4. Build the RAG prompt
        prompt = build_rag_prompt(user_query, retrieved_chunks)

        # 5. Generate the answer
        augmented_response = generate_answer(
            self.generation_client,
            prompt,
            model=generation_model_name
        )
        return augmented_response

if __name__ == "__main__":
    pipeline = RAGPipeline()
    
    import argparse
    parser = argparse.ArgumentParser(description='Query the RAG model with a question.')
    parser.add_argument('query', type=str, help='The question you want to ask.')
    args = parser.parse_args()

    response = pipeline.query(args.query)
    print("\n--- Augmented Response ---")
    print(response)
