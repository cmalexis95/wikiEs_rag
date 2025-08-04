from transformers import AutoTokenizer
from datasets import load_dataset
from openai import OpenAI
import argparse
import yaml
import faiss 

from rag_utils import embedding_tools, text_processing
from rag_utils.vector_store import VectorStore 

def load_config(config_path='config.yaml'):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)
    
n_seed = 42

def main():   
    config = load_config()
    client = OpenAI(base_url=config['embedding_client']['base_url'], api_key='llamacpp')
    embedding_model_name = config['embedding_client']['name']

    parser = argparse.ArgumentParser(description='Process a dataset to create embeddings and a FAISS index.')
    parser.add_argument('--chunk_size', default=config['text_processing']['chunk_size'], type=int,
                        help='Size of text chunks.')
    parser.add_argument('--overlap_factor', default=config['text_processing']['overlap_factor'], type=float,
                        help='Overlap factor between chunks.')
    parser.add_argument('--samples', default=config['text_processing']['n_samples'], type=int,
                        help='Number of samples to process from the dataset.')
    
    args = parser.parse_args()
  
    print("Loading dataset...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.es")
    train_data = ds['train'] 
    subset = train_data.shuffle(seed=n_seed).select(range(args.samples))
    print(f"Selected {args.samples} samples from the dataset.")

    print("Initializing tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen3-8B')
    
    print("Extracting chunks...")
    chunk_data = text_processing.extract_chunks(data=subset, 
                                                tokenizer=tokenizer, 
                                                chunk_size=args.chunk_size,
                                                overlap_factor= args.overlap_factor,
                                                verbose=True)

    all_chunks = [entry['chunk'] for entry in chunk_data]
    
    print("Getting embeddings for all chunks...")
    embeddings = embedding_tools.get_embeddings(client, all_chunks, embedding_model_name)
    
    print("Building FAISS index...")
    # Initialize VectorStore with dummy index and chunk_data, then build the index
    # The actual index will be built by the build_index method
    dummy_index = faiss.IndexFlatIP(len(embeddings[0])) # Create a dummy index for initialization
    vector_store_instance = VectorStore(dummy_index, chunk_data)
    vector_store_instance.build_index(embeddings)

    chunks_path = config['artifacts']['chunks_path']
    index_path = config['artifacts']['index_path']

    print(f"Saving artifacts to {chunks_path} and {index_path}...")
    vector_store_instance.save_artifacts(index_path, chunks_path)
    
    print(f"FAISS index contains {vector_store_instance.index.ntotal} vectors.")
    print("Data processing complete. Artifacts saved.")

if __name__ == "__main__":
    main()
