import hashlib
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
    """Split text into overlapping character chunks."""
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
    """Extract per-page text, replace prior chunks for this file, and index via deterministic IDs."""
    digest = hashlib.sha256(pdf_bytes).hexdigest()[:12]
    reader = PdfReader(io.BytesIO(pdf_bytes))

    docs: list[Document] = []
    ids: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        for idx, chunk in enumerate(_chunk_text(page_text)):
            docs.append(
                Document(
                    page_content=f"[PDF: {filename} | p.{page_num}]\n{chunk}",
                    metadata={
                        "role": "Document",
                        "source": filename,
                        "page": page_num,
                        "chunk": idx,
                        "sha256": digest,
                    },
                )
            )
            ids.append(f"{digest}:p{page_num}:c{idx}")

    if not docs:
        raise ValueError("No extractable text found in this PDF.")

    # Replace stale chunks if the same filename is re-uploaded
    try:
        vector_store.delete(where={"$and": [{"role": "Document"}, {"source": filename}]})
    except Exception:
        pass

    vector_store.add_documents(docs, ids=ids)
    return {
        "filename": filename,
        "pages": len(reader.pages),
        "chunks": len(docs),
        "sha256": digest,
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


def retrieve_context_with_sources(
    query: str,
    k: int = 5,
    fetch_k: int = 20,
    lambda_mult: float = 0.6,
) -> tuple[str, list[dict]]:
    """Retrieve diverse context via Maximal Marginal Relevance (MMR) with similarity scores."""
    total = vector_store._collection.count()
    if total == 0:
        return "No relevant past conversation or documents found.", []

    effective_k = min(k, total)
    effective_fetch_k = max(effective_k, min(fetch_k, total))
    query_embedding = embeddings.embed_query(query)

    mmr_docs = vector_store.max_marginal_relevance_search_by_vector(
        query_embedding,
        k=effective_k,
        fetch_k=effective_fetch_k,
        lambda_mult=lambda_mult,
    )
    scored = vector_store.similarity_search_by_vector_with_relevance_scores(
        query_embedding,
        k=effective_fetch_k,
    )
    distance_by_content = {doc.page_content: dist for doc, dist in scored}

    sources: list[dict] = []
    for doc in mmr_docs:
        meta = doc.metadata or {}
        dist = distance_by_content.get(doc.page_content)
        score = round(1.0 / (1.0 + max(0.0, float(dist))), 3) if dist is not None else None
        preview = " ".join(doc.page_content.split())
        if len(preview) > 160:
            preview = preview[:157] + "..."
        sources.append({
            "role": meta.get("role", "Memory"),
            "source": meta.get("source"),
            "page": meta.get("page"),
            "score": score,
            "snippet": preview,
        })

    context = "\n\n".join(doc.page_content for doc in mmr_docs)
    return context, sources


def retrieve_context(query: str, k: int = 5) -> str:
    """Retrieve the top-k MMR-diverse past messages and document chunks."""
    context, _ = retrieve_context_with_sources(query, k=k)
    return context
