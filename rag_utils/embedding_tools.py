from openai import OpenAI

def get_embeddings(client: OpenAI, input: list[str], model: str, batch_size: int = 512) -> list[list[float]]:
    all_embeddings = []
    total_inputs = len(input)
    print(f'Computing embeddings on {total_inputs} inputs in batches of {batch_size}...')

    for i in range(0, total_inputs, batch_size):
        batch = input[i:i + batch_size]
        print(f'Processing batch {i // batch_size + 1}/{(total_inputs + batch_size - 1) // batch_size} ({len(batch)} inputs)...')
        response = client.embeddings.create(input=batch, model=model)
        all_embeddings.extend([item.embedding for item in response.data])
    return all_embeddings
