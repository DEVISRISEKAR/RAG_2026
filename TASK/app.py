
import os
import gradio as gr

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

print("Starting Class Advisor RAG Chatbot...")

# 1. Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")

# 2. Check API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found. Please check your .env file.")

# 3. Load embedding model
print("Loading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Connect to ChromaDB
print("Connecting to ChromaDB...")

vectorstore = Chroma(
    persist_directory=CHROMA_DIR,
    embedding_function=embeddings,
    collection_name="student_rag"
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

# 5. Connect Groq LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# 6. Create prompt
prompt = ChatPromptTemplate.from_template("""
You are a helpful Class Advisor chatbot.

Answer the student's question using ONLY the information
provided in the PDF context below.

Instructions:
1. Understand the exact question.
2. Give only information relevant to that question.
3. Provide exact numbers, percentages, dates, amounts and rules
   whenever they are available in the context.
4. If the question asks about attendance, explain the eligibility
   percentage and related conditions.
5. If the question asks about internal marks, explain the mark
   distribution.
6. If the question asks about examinations, explain the relevant
   exam rules and passing requirements.
7. If the question asks about fees or scholarships, provide the
   relevant dates, amounts and conditions.
8. If the question asks about library rules, explain borrowing
   limits, duration and fines.
9. Do not mix unrelated topics.
10. If the answer is not available in the PDF, say:
    "This information is not available in the provided documents."

PDF CONTEXT:
{context}

STUDENT QUESTION:
{question}

ANSWER:
""")

# 7. Chat function
def chat(message, history):
    try:
        retrieved_docs = retriever.invoke(message)

        if not retrieved_docs:
            return "This information is not available in the provided documents."

        context = "\n\n".join(
            doc.page_content for doc in retrieved_docs
        )

        response = llm.invoke(
            prompt.format(
                context=context,
                question=message
            )
        )

        return response.content

    except Exception as e:
        return f"Error: {str(e)}"


# 8. Create chatbot interface
demo = gr.ChatInterface(
    fn=chat,
    title="Class Advisor RAG Chatbot",
    description="Ask questions about academic regulations and student guidelines."
)

# 9. Launch chatbot
if __name__ == "__main__":
    demo.launch()

