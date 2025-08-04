import numpy as np
import faiss
import json

def load_artifacts(index_path: str, chunks_path: str):
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunk_data = json.load(f)
    index = faiss.read_index(index_path)
    return VectorStore(index, chunk_data)

class VectorStore:
    def __init__(self, index: faiss.IndexFlatIP, chunk_data: list[dict]):
        self.index = index
        self.chunk_data = chunk_data

    def build_index(self, embeddings: list[list[float]]):
        if not embeddings:
            raise ValueError("Embeddings list cannot be empty.")
        embedding_dim = len(embeddings[0])
        xb = np.array(embeddings).astype('float32')
        faiss.normalize_L2(xb)

        self.index = faiss.IndexFlatIP(embedding_dim)
        self.index.add(xb) # type: ignore

    def search_index(self, v: list[list[float]], top_k: int = 5) -> tuple[np.ndarray, np.ndarray]:
        v_np = np.array(v).astype('float32')
        faiss.normalize_L2(v_np)

        distances, indices = self.index.search(v_np, top_k) # Perform the search
        return distances[0], indices[0]

    def retrieve_top_chunks(self, query_vector: list[list[float]], top_k: int = 5) -> list[dict]:
        distances, indices = self.search_index(query_vector, top_k)
        results = [{"text": self.chunk_data[i]['chunk'], "score": float(distances[j])} for j, i in enumerate(indices)]
        return results

    def save_artifacts(self, index_path: str, chunks_path: str):
        with open(chunks_path, 'w', encoding='utf-8') as f:
            json.dump(self.chunk_data, f, ensure_ascii=False, indent=4)

        faiss.write_index(self.index, index_path)
