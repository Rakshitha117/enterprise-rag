from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_db = FAISS.load_local(
    "faiss_index",
    embedding_model,
    allow_dangerous_deserialization=True
)

retriever = vector_db.as_retriever(
    search_kwargs={"k": 3}
)

question = "How many annual leave days do employees receive?"

docs = retriever.invoke(question)

for i, doc in enumerate(docs, start=1):
    print("\n")
    print("=" * 50)
    print(f"DOCUMENT {i}")
    print("=" * 50)

    print(doc.page_content)