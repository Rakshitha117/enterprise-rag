from langchain_community.document_loaders import TextLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_huggingface import HuggingFaceEmbeddings


# Load file
loader = TextLoader("data/hr/leave_policy.md")
documents = loader.load()


# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_documents(documents)


# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Model Loaded")


# Take first chunk
first_chunk = chunks[0].page_content

print("\nFirst Chunk:\n")
print(first_chunk)


# Convert chunk to vector
vector = embedding_model.embed_query(first_chunk)

print("\nVector Length:")
print(len(vector))

print("\nFirst 10 Values:")
print(vector[:10])