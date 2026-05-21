import streamlit as st
import ollama
import os

# -------------------------------
# Page Configuration
# -------------------------------

st.set_page_config(
    page_title="RAG Chatbot",
    layout="centered"
)

st.title("RAG Chatbot with Ollama")
st.write("Ask questions from your local dataset using RAG.")

# -------------------------------
# Models
# -------------------------------
EMBEDDING_MODEL = "huggingface.co/CompendiumLabs/bge-base-en-v1.5-gguf"
LANGUAGE_MODEL = "huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF"

# -------------------------------
# Initialize Vector Database
# -------------------------------

@st.cache_resource
def initialize_vector_db():

    dataset_path = "cat-facts.txt"

    # Create dataset file if not exists
    if not os.path.exists(dataset_path):

        with open(dataset_path, "w", encoding="utf-8") as f:

            f.write("Cats sleep for 12 to 16 hours a day.\n")
            f.write("Cats use whiskers to measure spaces.\n")
            f.write("A group of cats is called a clowder.\n")
            f.write("Cats cannot taste sweetness.\n")
            f.write("Cats have excellent night vision.\n")

    # Read dataset
    with open(dataset_path, "r", encoding="utf-8", errors="ignore") as file:

        dataset = file.readlines()

    VECTOR_DB = []

    progress_bar = st.progress(0)

    status_text = st.empty()

    # Generate embeddings
    for i, chunk in enumerate(dataset):

        chunk = chunk.strip()

        if not chunk:
            continue

        status_text.text(f"Generating embedding {i+1}/{len(dataset)}")

        embedding = ollama.embed(
            model=EMBEDDING_MODEL,
            input=chunk
        )['embeddings'][0]

        VECTOR_DB.append((chunk, embedding))

        progress_bar.progress((i + 1) / len(dataset))

    status_text.empty()
    progress_bar.empty()

    return VECTOR_DB


# Load vector database
with st.spinner("Initializing vector database..."):

    VECTOR_DB = initialize_vector_db()

# -------------------------------
# Cosine Similarity
# -------------------------------

def cosine_similarity(a, b):

    dot_product = sum([x * y for x, y in zip(a, b)])

    norm_a = sum([x ** 2 for x in a]) ** 0.5

    norm_b = sum([x ** 2 for x in b]) ** 0.5

    if norm_a == 0 or norm_b == 0:
        return 0

    return dot_product / (norm_a * norm_b)

# -------------------------------
# Retrieval Function
# -------------------------------

def retrieve(query, top_n=3):

    query_embedding = ollama.embed(
        model=EMBEDDING_MODEL,
        input=query
    )['embeddings'][0]

    similarities = []

    for chunk, embedding in VECTOR_DB:

        similarity = cosine_similarity(query_embedding, embedding)

        similarities.append((chunk, similarity))

    similarities.sort(key=lambda x: x[1], reverse=True)

    return similarities[:top_n]

# -------------------------------
# Sidebar
# -------------------------------

with st.sidebar:

    st.header("Database Info")

    st.success(f"Loaded {len(VECTOR_DB)} chunks")

    st.markdown("---")

    st.subheader("Retrieved Chunks")

    context_placeholder = st.empty()

# -------------------------------
# User Input
# -------------------------------

input_query = st.text_input(
    "Ask a Question",
    placeholder="Example: Do cats sleep a lot?"
)

# -------------------------------
# Main Logic
# -------------------------------

if input_query:

    retrieved_knowledge = retrieve(input_query)

    # Show retrieved chunks in sidebar
    with context_placeholder.container():

        for chunk, similarity in retrieved_knowledge:

            st.markdown(f"### Similarity: {similarity:.4f}")

            st.write(chunk)

            st.markdown("---")

    # Create prompt
    instruction_prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the provided context.

Context:
{'\n'.join([chunk for chunk, similarity in retrieved_knowledge])}
"""

    st.subheader("Chatbot Response")

    response_placeholder = st.empty()

    full_response = ""

    try:

        stream = ollama.chat(
            model=LANGUAGE_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": instruction_prompt
                },
                {
                    "role": "user",
                    "content": input_query
                }
            ],
            stream=True
        )

        # Stream response
        for chunk in stream:

            token = chunk['message']['content']

            full_response += token

            response_placeholder.markdown(full_response + "▌")

        # Final response
        response_placeholder.markdown(full_response)

    except Exception as e:

        st.error(f"Error: {e}")