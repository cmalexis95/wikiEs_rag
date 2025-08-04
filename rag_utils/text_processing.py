def preprocess_text(text: str, tokenizer, verbose: bool = False) -> list[int]:
    text = ' '.join(text.split())
    tokens = tokenizer.tokenize(text)
    
    if verbose:
        print(f'Character length: {len(text)} - Token length: {len(tokens)}')
    return tokens

def chunk_sequence(tokens: list[int], tokenizer, chunk_size: int = 500, overlap_factor: float = 0.2, verbose: bool = False) -> list[int]:
    overlap = int(overlap_factor * chunk_size)

    chunks = []
    index = 0

    while index < len(tokens):
        chunk = tokens[index : index + chunk_size]
        chunks.append(tokenizer.convert_tokens_to_string(chunk))

        index += (chunk_size - overlap)
    
    if verbose:
        print(f'Number of chunks: {len(chunks)}')
    return chunks

def extract_chunks(data, tokenizer, chunk_size: int = 500, overlap_factor: float = 0.2, verbose: bool = False) -> list[dict]:
    chunk_data = []
    token_count = 0
    for row in data:
        tokens  = preprocess_text(row['text'], tokenizer, verbose)
        chunks = chunk_sequence(tokens, tokenizer, chunk_size, overlap_factor, verbose)
        
        for chunk in chunks:
            chunk_data.append({'id': row['id'], 'chunk': chunk})
        token_count += len(tokens)

    if verbose:
        print(f'Total number of chunks: {len(chunk_data)}')
        print(f'Total number of tokens: {token_count}')
    return chunk_data