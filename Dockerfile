FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8080

# Tesseract and Poppler are needed for OCR
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install the smaller CPU version of PyTorch first
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8080

# Load the sample documents, then start the app
CMD ["sh", "-c", "python ingest_sample_kb.py && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
