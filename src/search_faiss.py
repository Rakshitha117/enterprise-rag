from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded")


# Load FAISS index
vector_db = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

print("FAISS index loaded")


# User question
question = "How many annual leave days do employees receive?"

print("\nQuestion:")
print(question)


# Search
results = vector_db.similarity_search(
    question,
    k=3
)

print("\nTop Results:\n")

for i, doc in enumerate(results, start=1):
    print("=" * 50)
    print(f"RESULT {i}")
    print("=" * 50)

    print(doc.page_content)

    print("\nMetadata:")
    print(doc.metadata)

    print()