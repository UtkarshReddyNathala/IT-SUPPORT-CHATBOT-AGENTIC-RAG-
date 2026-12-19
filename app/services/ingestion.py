import os
import uuid
from pathlib import Path

import pytesseract
from PIL import Image
from pdf2image import convert_from_path
from docx import Document as DocxDocument

from langchain_community.document_loaders import WebBaseLoader, PyPDFLoader, BSHTMLLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import BASE_DIR

HTML_TYPES = {".html", ".htm"}
TEXT_TYPES = {".txt", ".md"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg"}
SUPPORTED = {".pdf", ".docx"} | HTML_TYPES | TEXT_TYPES | IMAGE_TYPES


# Use a short path like data/sample_kb/file.pdf as the source name
def get_source(path: Path) -> str:
    path = Path(path).resolve()
    if path.is_relative_to(BASE_DIR):
        return path.relative_to(BASE_DIR).as_posix()
    return path.as_posix()


# Read the text from each page of a scanned PDF
def load_scanned_pdf(path: Path) -> list[Document]:
    docs = []
    page_images = convert_from_path(str(path))

    for page_number, page_image in enumerate(page_images, start=1):
        extracted_text = pytesseract.image_to_string(page_image)

        if extracted_text.strip():
            docs.append(
                Document(
                    page_content=extracted_text,
                    metadata={"source_type": "Scanned PDF OCR", "page": page_number}
                )
            )

    return docs


# Read one file and return its text as LangChain documents
def load_file(path: Path) -> list[Document]:
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
        loaded_docs = loader.load()
        source_type = "PDF"

        # No selectable text means the PDF is scanned, so use OCR
        if not any(doc.page_content.strip() for doc in loaded_docs):
            loaded_docs = load_scanned_pdf(path)
            source_type = "Scanned PDF OCR"

    elif suffix in HTML_TYPES:
        loader = BSHTMLLoader(str(path), open_encoding="utf-8")
        loaded_docs = loader.load()
        source_type = "HTML"

    elif suffix in TEXT_TYPES:
        loader = TextLoader(str(path), encoding="utf-8")
        loaded_docs = loader.load()
        source_type = "Text"

    elif suffix == ".docx":
        docx_file = DocxDocument(str(path))
        text = "\n".join(p.text for p in docx_file.paragraphs if p.text.strip())
        loaded_docs = [Document(page_content=text)]
        source_type = "DOCX"

    elif suffix in IMAGE_TYPES:
        image = Image.open(path)
        extracted_text = pytesseract.image_to_string(image)
        loaded_docs = [Document(page_content=extracted_text)]
        source_type = "Image OCR"

    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    for doc in loaded_docs:
        doc.metadata["source"] = get_source(path)
        doc.metadata["source_type"] = source_type

    # Remove empty documents
    return [doc for doc in loaded_docs if doc.page_content.strip()]


# Read the text of one web page
def load_web_page(url: str) -> list[Document]:
    loader = WebBaseLoader(
        web_paths=(url,),
        requests_kwargs={
            "headers": {"User-Agent": "Mozilla/5.0 Agentic-RAG-Demo"}
        }
    )
    loaded_docs = loader.load()

    for doc in loaded_docs:
        doc.metadata["source"] = url
        doc.metadata["source_type"] = "Web"

    return [doc for doc in loaded_docs if doc.page_content.strip()]


# Split documents into larger chunks with some overlapping text
def create_parent_docs(raw_docs: list[Document]) -> list[Document]:
    parent_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1600,
        chunk_overlap=200,
        add_start_index=True
    )

    parent_docs = parent_splitter.split_documents(raw_docs)

    # Add document details and a unique ID to each parent chunk
    for doc in parent_docs:
        source = doc.metadata.get("source", "Unknown source")
        title = doc.metadata.get("title") or os.path.basename(str(source).split("?")[0])
        section = doc.metadata.get("section", "General content")

        doc.metadata["document_title"] = title
        doc.metadata["section"] = section
        doc.metadata["source"] = source
        doc.metadata["parent_id"] = str(uuid.uuid4())

        # Add document details at the beginning of each chunk
        doc.page_content = (
            f"Document: {title}\nSection: {section}\nSource: {source}\n\n"
            + doc.page_content
        )

    return parent_docs


# Split each parent chunk into smaller child chunks
def create_child_docs(parent_docs: list[Document]) -> list[Document]:
    child_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        add_start_index=True
    )

    child_docs = []

    for parent in parent_docs:
        children = child_splitter.split_documents([parent])

        for child in children:
            child.metadata["child_id"] = str(uuid.uuid4())
            # Keep the parent text with the child, so the parent can be found after a restart
            child.metadata["parent_text"] = parent.page_content
            child_docs.append(child)

    return child_docs
