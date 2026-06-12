from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from langchain_ollama import OllamaLLM


# -------------------
# Embedding Model
# -------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# -------------------
# Load Vector DB
# -------------------

vector_db = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)


# -------------------
# Create Retriever
# -------------------

retriever = vector_db.as_retriever(
    search_kwargs={"k": 3}
)


# -------------------
# Load LLM
# -------------------

llm = OllamaLLM(
    model="qwen2.5:1.5b"
)


# -------------------
# Question
# -------------------

question = "any informtion about leave enchasment if yes how?"


# -------------------
# Retrieve Docs
# -------------------

docs = retriever.invoke(question)


# -------------------
# Build Context
# -------------------

context = "\n\n".join(
    doc.page_content
    for doc in docs
)


# -------------------
# Prompt
# -------------------

prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{question}

Answer:
"""


# -------------------
# Generate Answer
# -------------------

response = llm.invoke(prompt)

print("\nANSWER:\n")
print(response)