import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

vector_store = Chroma(
    collection_name="chat_memory",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

def save_message(role: str, content: str):
    doc = Document(
        page_content=f"{role}: {content}",
        metadata={"role": role}
    )
    vector_store.add_documents([doc])

def retrieve_context(query: str, k: int = 3) -> str:
    results = vector_store.similarity_search(query, k=k)
    if not results:
        return "No relevant past conversation found."
    return "\n".join([doc.page_content for doc in results])
