from pathlib import Path

from app.core.config import get_settings
from app.rag.vectorstore import add_documents
from app.services.ingestion import load_file, load_web_page, SUPPORTED

settings = get_settings()

# Optional web pages to add to the knowledge base. Leave the list empty if you do not need it.
WEB_URLS = [
    # "https://example.com/it-help-page"
]

folder = Path(settings.sample_kb_dir)
files = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in SUPPORTED]

raw_docs = []

for path in files:
    raw_docs.extend(load_file(path))

for url in WEB_URLS:
    raw_docs.extend(load_web_page(url))

parent_docs, ids = add_documents(raw_docs)

print(f"Indexed {len(files)} files and {len(WEB_URLS)} web pages")
print("Parent chunks:", len(parent_docs))
print("Child chunks saved in Chroma:", len(ids))
