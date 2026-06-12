from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# Load document
loader = TextLoader("data/hr/leave_policy.md")
documents = loader.load()

print("Documents:", len(documents))


# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_documents(documents)

print("Chunks:", len(chunks))


# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded")


# Create FAISS index
vector_db = FAISS.from_documents(
    documents=chunks,
    embedding=embedding_model
)

print("FAISS index created")


# Save to disk
vector_db.save_local("faiss_index")

print("Saved to disk")