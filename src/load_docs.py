# from langchain_core.documents import Document

# doc = Document(
#     page_content="Employees receive 25 annual leave days.",
#     metadata={
#         "source": "leave_policy.md"
#     }
# )

# print(doc)

from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import TextLoader

# Create loader object
loader = TextLoader("data/hr/leave_policy.md")

# Load file
docs = loader.load()

print(type(docs))
print(f"Number of documents: {len(docs)}")

print("\nFirst document:\n")
print(docs[0])