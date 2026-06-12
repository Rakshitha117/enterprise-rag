from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
loader=TextLoader("data/hr/leave_policy.md")
docs=loader.load()
# print(docs)
print(f"Documents loaded: {len(docs)}")
# Create splitter
splitter=RecursiveCharacterTextSplitter(chunk_size=100,chunk_overlap=20)
# Split documents
chunks=splitter.split_documents(docs)

print(f"Chunks created: {len(chunks)}")
# print(chunks)

# for i, chunk in enumerate(chunks):
#     print("\n" + "=" * 50)
#     print(f"CHUNK {i+1}")
#     print("=" * 50)

#     print(chunk.page_content)

# print(type(chunks[0]))