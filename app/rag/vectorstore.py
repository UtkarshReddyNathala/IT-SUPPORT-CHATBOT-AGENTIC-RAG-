from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import get_settings
from app.services.ingestion import create_parent_docs, create_child_docs

settings = get_settings()

_embeddings = None
_vectorstore = None
_bm25_retriever = None
_parent_store = None


# Load the embedding model only once
def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=settings.embedding_model,
            encode_kwargs={"normalize_embeddings": True}
        )
    return _embeddings


# Connect to the Chroma database only once
def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = Chroma(
            collection_name=settings.chroma_collection,
            embedding_function=get_embeddings(),
            persist_directory=settings.chroma_dir
        )
    return _vectorstore


# Build the BM25 retriever and the parent store from the chunks saved in Chroma
def load_chunks():
    global _bm25_retriever, _parent_store

    saved = get_vectorstore().get(include=["documents", "metadatas"])
    child_docs = [
        Document(page_content=text, metadata=metadata)
        for text, metadata in zip(saved["documents"], saved["metadatas"])
    ]

    parent_store = {}
    for child in child_docs:
        metadata = dict(child.metadata)
        parent_text = metadata.pop("parent_text")
        parent_store[metadata["parent_id"]] = Document(
            page_content=parent_text,
            metadata=metadata
        )

    bm25_retriever = None
    if child_docs:
        bm25_retriever = BM25Retriever.from_documents(child_docs)
        bm25_retriever.k = settings.search_k

    _bm25_retriever = bm25_retriever
    _parent_store = parent_store


# Keyword search
def get_bm25_retriever():
    if _parent_store is None:
        load_chunks()
    return _bm25_retriever


# Meaning-based search
def get_semantic_retriever():
    return get_vectorstore().as_retriever(
        search_kwargs={"k": settings.search_k}
    )


# Parent chunks, stored by their unique ID
def get_parent_store():
    if _parent_store is None:
        load_chunks()
    return _parent_store


# Split documents into parent and child chunks, and save them in Chroma
def add_documents(raw_docs: list[Document]):
    parent_docs = create_parent_docs(raw_docs)
    child_docs = create_child_docs(parent_docs)

    if not child_docs:
        raise ValueError("No readable text was found in the document.")

    vectorstore = get_vectorstore()
    sources = {doc.metadata["source"] for doc in child_docs}
    old_ids = []
    for source in sources:
        old_ids.extend(vectorstore.get(where={"source": source}, include=[])["ids"])

    ids = vectorstore.add_documents(
        documents=child_docs,
        ids=[doc.metadata["child_id"] for doc in child_docs]
    )

    # If the same file was added before, remove its old chunks
    if old_ids:
        vectorstore.delete(ids=old_ids)

    load_chunks()
    return parent_docs, ids
