
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

print("Connecting to ChromaDB...")

# Load the same embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to existing vector database
vector_db = Chroma(
    collection_name="Class_Advisor_Student_Database_Guide",
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# Check stored documents
print("Stored document chunks:", vector_db._collection.count())

# Ask a sample question
question = "What are the attendance requirements?"

results = vector_db.similarity_search(question, k=3)

print("\nQuestion:", question)
print("\nRetrieved information:")

for i, doc in enumerate(results, 1):
    print(f"\nResult {i}:")
    print(doc.page_content)
    print("Page:", doc.metadata.get("page", "Unknown"))
