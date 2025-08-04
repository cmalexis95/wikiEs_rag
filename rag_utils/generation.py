from openai import OpenAI

def get_detailed_instruct(task_description: str, query: str) -> list[str]:
    return [f'Instruct: {task_description}\nQuery: {query}']

def build_rag_prompt(query: str, retrieved_chunks: list[dict]) -> str:
    context = "\n\n".join(chunk["text"] for chunk in retrieved_chunks)
    prompt = (
        "Utilice la información que se proporciona a continuación para responder a la pregunta..\n\n"
        f"Contexto:\n{context}\n\n"
        f"Pregunta:\n{query}\n\n"
        "Respuesta:"
    )
    return prompt

def generate_answer(client: OpenAI, prompt: str, model: str) -> str:
    print('Generating the response...')
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Eres un asistente muy útil."},
            {"role": "user", "content": prompt}
        ],
    )
    return response.choices[0].message.content