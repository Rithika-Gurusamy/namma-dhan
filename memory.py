import io
import os
from dotenv import load_dotenv
from pypdf import PdfReader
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
    """Persist a single chat turn in ChromaDB."""
    doc = Document(
        page_content=f"{role}: {content}",
        metadata={"role": role}
    )
    vector_store.add_documents([doc])


def _chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Split extracted PDF text into overlapping character chunks."""
    chunks = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


def ingest_pdf(filename: str, pdf_bytes: bytes) -> dict:
    """Extract text from PDF bytes, chunk it, and store embeddings in ChromaDB."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    full_text = "\n\n".join(text.strip() for text in pages_text if text.strip())
    if not full_text:
        raise ValueError("No extractable text found in this PDF.")

    chunks = _chunk_text(full_text)
    docs = [
        Document(
            page_content=f"[PDF: {filename}]\n{chunk}",
            metadata={"role": "Document", "source": filename, "chunk": idx}
        )
        for idx, chunk in enumerate(chunks)
    ]
    vector_store.add_documents(docs)
    return {
        "filename": filename,
        "pages": len(reader.pages),
        "chunks": len(docs),
    }


def list_uploaded_pdfs() -> list[str]:
    """Return sorted unique filenames of PDFs stored in ChromaDB."""
    try:
        data = vector_store.get(where={"role": "Document"}, include=["metadatas"])
    except Exception:
        return []
    metadatas = data.get("metadatas") or []
    sources = {meta.get("source") for meta in metadatas if isinstance(meta, dict) and meta.get("source")}
    return sorted(sources)


def retrieve_context(query: str, k: int = 5) -> str:
    """Retrieve the top-k relevant past messages and document chunks."""
    results = vector_store.similarity_search(query, k=k)
    if not results:
        return "No relevant past conversation or documents found."
    return "\n\n".join([doc.page_content for doc in results])
