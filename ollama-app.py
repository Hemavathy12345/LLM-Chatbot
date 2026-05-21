import ollama

# Load dataset from text file
dataset = []

with open("cat-facts.txt", "r", encoding="utf-8") as file:
    dataset = file.readlines()

print(f"Loaded {len(dataset)} entries")


# Models
EMBEDDING_MODEL = "huggingface.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest"

LANGUAGE_MODEL = "huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF"


# Vector database
VECTOR_DB = []


# Function to add chunks to vector database
def add_chunk_to_database(chunk):

    embedding = ollama.embed(
        model=EMBEDDING_MODEL,
        input=chunk
    )['embeddings'][0]

    VECTOR_DB.append((chunk, embedding))


# Store all chunks in vector DB
for i, chunk in enumerate(dataset):

    add_chunk_to_database(chunk)

    print(f"Added chunk {i+1}/{len(dataset)} to database")


# Cosine similarity function
def cosine_similarity(a, b):

    dot_product = sum([x * y for x, y in zip(a, b)])

    norm_a = sum([x ** 2 for x in a]) ** 0.5
    norm_b = sum([x ** 2 for x in b]) ** 0.5

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot_product / (norm_a * norm_b)


# Retrieval function
def retrieve(query, top_n=3):

    query_embedding = ollama.embed(
        model=EMBEDDING_MODEL,
        input=query
    )['embeddings'][0]

    similarities = []

    for chunk, embedding in VECTOR_DB:

        similarity = cosine_similarity(query_embedding, embedding)

        similarities.append((chunk, similarity))

    # Sort by highest similarity
    similarities.sort(key=lambda x: x[1], reverse=True)

    return similarities[:top_n]


# User query
input_query = input("Ask me a question: ")


# Retrieve relevant chunks
retrieved_knowledge = retrieve(input_query)


# Print retrieved chunks
print("\nRetrieved Knowledge:\n")

for chunk, similarity in retrieved_knowledge:

    print(f"Similarity: {similarity:.4f}")

    print(chunk)

    print("-" * 50)


# Create instruction prompt
instruction_prompt = f"""
You are a helpful AI chatbot.

Answer ONLY using the provided context below.
Do not make up information.

Context:
{'\n'.join([chunk for chunk, similarity in retrieved_knowledge])}
"""


# Generate response using Ollama
stream = ollama.chat(
    model=LANGUAGE_MODEL,
    messages=[
        {
            'role': 'system',
            'content': instruction_prompt
        },
        {
            'role': 'user',
            'content': input_query
        }
    ],
    stream=True
)


# Print chatbot response
print("\nChatbot Response:\n")

for chunk in stream:

    print(chunk['message']['content'], end='', flush=True)