
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os
import glob

print("Starting Student RAG PDF Ingestion...")

# Project folders
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")

# 1. Find all PDF files
pdf_files = glob.glob(os.path.join(DATA_DIR, "*.pdf"))

if not pdf_files:
    raise FileNotFoundError(
        "No PDF files found. Please place a PDF inside the data folder."
    )

print("PDF files found:", len(pdf_files))

# 2. Load all PDFs
documents = []

for pdf_path in pdf_files:
    print("Loading PDF:", os.path.basename(pdf_path))

    loader = PyPDFLoader(pdf_path)
    pdf_documents = loader.load()

    for doc in pdf_documents:
        doc.metadata["source"] = os.path.basename(pdf_path)

    documents.extend(pdf_documents)

print("Total pages loaded:", len(documents))

# 3. Remove empty pages
documents = [
    doc for doc in documents
    if doc.page_content and doc.page_content.strip()
]

if not documents:
    raise ValueError("No readable text found in the PDF files.")

print("Pages containing text:", len(documents))

# 4. Split PDF text into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)

print("Total text chunks:", len(chunks))

# 5. Create embedding model
print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 6. Store chunks in ChromaDB
print("Creating ChromaDB vector database...")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=CHROMA_DIR,
    collection_name="student_rag"
)

print("PDF ingestion completed successfully!")
print("Total chunks stored:", len(chunks))
print("Vector database location:", CHROMA_DIR)
