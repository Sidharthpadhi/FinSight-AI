"""
FinSight AI — RAG Tool (Production-Grade)
==========================================
Document ingestion and hybrid retrieval for the Research Agent.

PRODUCTION UPGRADE: HYBRID SEARCH
------------------------------------
Simple vector search has a known weakness: it can miss exact matches.
Example: "revenue of $4.2B in Q3" — vector search might return semantically
similar chunks about "revenue growth" but miss the exact $4.2B figure.

Solution: Ensemble Retrieval = BM25 (keyword) + Dense Vectors (semantic)
- BM25 excels at exact term matching (financial figures, names, dates)
- Dense vectors excel at semantic similarity (concepts, paraphrases)
- Ensemble combines both with configurable weights (40% BM25, 60% dense)

This is the retrieval architecture used in production RAG systems at
enterprise companies (Cohere, Elastic, LlamaIndex Enterprise, AWS Bedrock).

PIPELINE:
  Upload PDF → Chunk → Embed → Store in ChromaDB
  Query → [BM25 search + Vector search] → Ensemble merge → Return top-K
"""

import json
import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.retrievers import BM25Retriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.tools import tool
from langchain_core.documents import Document

from config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


# ─────────────────────────────────────────────────────────────────────────────
# Singletons
# ─────────────────────────────────────────────────────────────────────────────

_vector_store: Chroma = None
_bm25_retriever: BM25Retriever = None   # Invalidated on new document ingestion
_all_docs: List[Document] = []          # In-memory doc list for BM25

# Hybrid retrieval weights: 40% BM25 (keyword), 60% dense vector (semantic)
BM25_WEIGHT = 0.4
VECTOR_WEIGHT = 0.6
TOP_K_RETRIEVE = 10     # Documents returned per retriever before merging
MIN_RELEVANCE_SCORE = 0.50   # Minimum score for vector results to qualify


def get_vector_store() -> Chroma:
    """Returns the singleton ChromaDB instance."""
    global _vector_store
    if _vector_store is None:
        logger.info("Initializing ChromaDB vector store at %s", settings.chroma_db_path)
        embeddings = OpenAIEmbeddings(
            openai_api_key=settings.openai_api_key,
            model="text-embedding-3-small"
        )
        _vector_store = Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=embeddings,
            persist_directory=settings.chroma_db_path,
        )
        logger.info("ChromaDB initialized — %d chunks indexed", _get_chunk_count())
    return _vector_store


def _get_chunk_count() -> int:
    """Returns total number of indexed chunks without using private APIs."""
    try:
        vs = _vector_store or get_vector_store()
        return len(vs.get().get("ids", []))
    except Exception:
        return 0


def _build_bm25_retriever() -> BM25Retriever | None:
    """
    Builds a BM25 retriever from all documents currently in ChromaDB.
    BM25 is a keyword-based retrieval algorithm (TF-IDF variant) that
    excels at finding exact term matches — complementary to dense vectors.
    """
    global _bm25_retriever, _all_docs
    try:
        vs = get_vector_store()
        data = vs.get()
        if not data.get("documents"):
            logger.warning("No documents in ChromaDB — BM25 retriever not built")
            return None

        _all_docs = [
            Document(page_content=doc, metadata=meta)
            for doc, meta in zip(data["documents"], data["metadatas"])
        ]
        _bm25_retriever = BM25Retriever.from_documents(_all_docs, k=TOP_K_RETRIEVE)
        logger.info("BM25 retriever built from %d chunks", len(_all_docs))
        return _bm25_retriever
    except Exception as e:
        logger.error("Failed to build BM25 retriever: %s", e)
        return None


def get_ensemble_retriever() -> EnsembleRetriever | None:
    """
    Returns an EnsembleRetriever combining BM25 + ChromaDB vector search.

    Why ensemble?
    - BM25 finds chunks with exact term matches (great for numbers/names)
    - Dense vectors find chunks with similar meaning (great for concepts)
    - Ensemble with Reciprocal Rank Fusion (RRF) merges both result lists
      to get the best of both retrieval strategies.
    """
    bm25 = _bm25_retriever or _build_bm25_retriever()
    if bm25 is None:
        return None

    vector_retriever = get_vector_store().as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "k": TOP_K_RETRIEVE,
            "score_threshold": MIN_RELEVANCE_SCORE,
        }
    )

    return EnsembleRetriever(
        retrievers=[bm25, vector_retriever],
        weights=[BM25_WEIGHT, VECTOR_WEIGHT],
    )


def _invalidate_bm25_cache():
    """Invalidates the BM25 retriever when new documents are ingested."""
    global _bm25_retriever, _all_docs
    _bm25_retriever = None
    _all_docs = []
    logger.info("BM25 cache invalidated — will rebuild on next search")


# ─────────────────────────────────────────────────────────────────────────────
# Document Ingestion Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def ingest_documents(file_paths: List[str]) -> dict:
    """
    Ingests one or more documents (PDF or TXT) into the vector store.

    Pipeline:
    1. Load document (PyPDF or TextLoader)
    2. Split into overlapping chunks (800 chars, 100 overlap)
    3. Embed each chunk with OpenAI text-embedding-3-small
    4. Store vectors + text in ChromaDB (persisted to disk)
    5. Invalidate BM25 cache so hybrid search uses new documents

    Args:
        file_paths: List of absolute paths to PDF or TXT files

    Returns:
        Summary dict with ingestion stats
    """
    vector_store = get_vector_store()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
    )

    all_chunks: List[Document] = []
    processed_files = []
    failed_files = []

    for file_path in file_paths:
        try:
            path = Path(file_path)

            if path.suffix.lower() == ".pdf":
                loader = PyPDFLoader(str(path))
            elif path.suffix.lower() in [".txt", ".md"]:
                loader = TextLoader(str(path), encoding="utf-8")
            else:
                failed_files.append(f"{path.name}: unsupported format")
                continue

            docs = loader.load()
            chunks = splitter.split_documents(docs)

            # Enrich metadata for citation and filtering
            for chunk in chunks:
                chunk.metadata["source_file"] = path.name
                chunk.metadata["file_path"] = str(path)
                chunk.metadata["file_type"] = path.suffix.lower()

            all_chunks.extend(chunks)
            processed_files.append(path.name)
            logger.info("Loaded %s → %d chunks", path.name, len(chunks))

        except Exception as e:
            logger.error("Failed to ingest %s: %s", file_path, e)
            failed_files.append(f"{Path(file_path).name}: {str(e)}")

    if all_chunks:
        vector_store.add_documents(all_chunks)
        _invalidate_bm25_cache()   # Force BM25 to rebuild with new docs
        logger.info("Indexed %d total chunks from %d files", len(all_chunks), len(processed_files))

    return {
        "status": "success" if processed_files else "failed",
        "processed_files": processed_files,
        "total_chunks_indexed": len(all_chunks),
        "failed_files": failed_files,
        "message": f"Indexed {len(all_chunks)} chunks from {len(processed_files)} files into ChromaDB.",
    }


# ─────────────────────────────────────────────────────────────────────────────
# TOOL: Search Financial Documents (Hybrid Retrieval)
# ─────────────────────────────────────────────────────────────────────────────

@tool
def search_financial_documents(query: str, source_file: str = None, n_results: int = 8) -> str:
    """
    Searches the internal financial document knowledge base using HYBRID retrieval
    (BM25 keyword search + dense vector semantic search combined via Ensemble).

    This dual-retrieval approach finds both:
    - Exact matches (specific numbers, dates, company names) via BM25
    - Semantically similar content (concepts, paraphrases) via vectors

    Use this tool when you need specific data from uploaded financial documents
    such as annual reports (10-K), earnings call transcripts, analyst reports,
    company filings, or research papers.

    Args:
        query: What you're looking for (e.g., "revenue growth Q3 2024", "debt obligations")
        source_file: The specific filename to restrict the search to (e.g. "ofss-software-limited-ar-2025-26.pdf"). Obtain this by calling get_knowledge_base_stats first. If provided, only chunks from this file are returned.
        n_results: Max results to return after retrieval + merging (default: 8)
    """
    try:
        ensemble = get_ensemble_retriever()

        if ensemble is None:
            # Fallback to pure vector search if BM25 unavailable
            logger.warning("Ensemble retriever unavailable — falling back to vector search")
            vs = get_vector_store()
            raw_results = vs.similarity_search(query, k=n_results)
            docs = raw_results
        else:
            docs = ensemble.invoke(query)

        if not docs:
            return (
                f"No documents found in the knowledge base for '{query}'. "
                f"Try uploading financial documents first, or try a broader search query."
            )

        # Filter by source_file strictly to prevent cross-contamination
        if source_file and source_file.lower() not in ("unknown", "", "none", "null"):
            docs = [
                d for d in docs
                if source_file.lower() in d.metadata.get("source_file", "").lower()
            ]
            if not docs:
                return (
                    f"No results found for '{query}' specifically within the document '{source_file}'. "
                    f"The information might not be in this document, or you may need to try a different query."
                )
            logger.debug("Source file filter applied — %d chunks retained", len(docs))

        # Deduplicate (ensemble can return same chunk from both retrievers)
        seen = set()
        unique_docs = []
        for doc in docs:
            key = doc.page_content[:100]
            if key not in seen:
                seen.add(key)
                unique_docs.append(doc)

        # Limit to requested n_results
        unique_docs = unique_docs[:n_results]

        formatted = []
        for i, doc in enumerate(unique_docs, 1):
            formatted.append({
                "rank": i,
                "source": doc.metadata.get("source_file", "Unknown"),
                "page": doc.metadata.get("page", "N/A"),
                "content": doc.page_content.strip(),
            })

        return json.dumps({
            "query": query,
            "source_file_filter": source_file,
            "retrieval_method": "hybrid (BM25 + dense vector ensemble)",
            "total_results": len(formatted),
            "results": formatted,
        }, indent=2)

    except Exception as e:
        logger.error("search_financial_documents failed: %s", e)
        return f"Document search failed: {str(e)}"


# ─────────────────────────────────────────────────────────────────────────────
# TOOL: Knowledge Base Stats
# ─────────────────────────────────────────────────────────────────────────────

@tool
def get_knowledge_base_stats() -> str:
    """
    Returns statistics about the current knowledge base:
    how many chunks are indexed, which documents are available,
    and whether the knowledge base is ready for search.

    Always call this first before searching to confirm documents are available.
    """
    try:
        vs = get_vector_store()
        data = vs.get()
        ids = data.get("ids", [])
        metadatas = data.get("metadatas") or []

        # Unique source files
        sources = sorted(set(
            m.get("source_file", "Unknown")
            for m in metadatas
        ))

        return json.dumps({
            "collection_name": settings.chroma_collection_name,
            "total_chunks_indexed": len(ids),
            "total_documents": len(sources),
            "documents_available": sources,
            "retrieval_mode": "hybrid (BM25 + dense vector ensemble)",
            "status": "ready" if len(ids) > 0 else "empty — please upload documents first",
        }, indent=2)

    except Exception as e:
        logger.error("get_knowledge_base_stats failed: %s", e)
        return f"Could not get knowledge base stats: {str(e)}"


# ─────────────────────────────────────────────────────────────────────────────
# EXPORT
# ─────────────────────────────────────────────────────────────────────────────

RAG_TOOLS = [search_financial_documents, get_knowledge_base_stats]
