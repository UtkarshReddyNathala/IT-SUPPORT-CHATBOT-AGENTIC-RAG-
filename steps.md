1. **`requirements.txt`** — Add all required libraries such as LangGraph, Groq, Chroma, Tavily, FastAPI, document loaders, etc.

2. **`.env`** — Configure the Groq and Tavily API keys, Groq model, embedding model, and other environment settings.

3. **`app/core/config.py`** — Load all `.env` configurations into the application using a centralized settings class.

4. **`data/sample_kb/`** — Add sample company IT documents such as VPN, password reset, MFA, and troubleshooting policies.

5. **`app/services/ingestion.py`** — Build the loading pipeline for PDF, HTML, web pages, TXT, Markdown, DOCX, images, and scanned PDFs (OCR), and split the text into parent and child chunks.

6. **`app/rag/vectorstore.py`** — Configure Hugging Face embeddings, store child chunks in Chroma, and create the BM25 and semantic retrievers.

7. **`ingest_sample_kb.py`** — Create a simple script that loads the sample documents, chunks them, and saves them in Chroma.

8. **`app/rag/state.py`** — Define the LangGraph shared state containing the question, retrieved documents, grades, answer, retries, citations, and trace.

9. **`app/rag/llm.py`** — Create the Groq LLM and the Tavily web search tool.

10. **`app/rag/retriever.py`** — Build the advanced retrieval: multi-query, hybrid search, RRF, and cross-encoder reranking.

11. **`app/rag/citations.py`** — Label each source so the answer can show where its information came from.

12. **`app/rag/guardrails.py`** — Block unsafe questions, prompt injection and shared secrets, and hide secrets in answers.

13. **`app/rag/workflow.py`** — Build the main Agentic RAG workflow: **Input Guardrail → Route → Retrieve → Grade → Web Search → Rewrite/Retry → Generate Answer → Output Guardrail**. The evidence grader returns good, partial or weak; a partial grade answers only from the documents and names the missing detail.

14. **`app/services/audit.py`** — Add audit logging so you can track questions, sources used, and the agent's execution path.

15. **`app/api/routes.py`** — Create FastAPI endpoints for chatting with the Agentic RAG system, uploading documents, health checks, and audit information.

16. **`app/main.py`** — Create the main FastAPI application and connect the API routes, templates, and static files.

17. **`templates/index.html`** — Build the main UI structure for chat, Agentic RAG workflow visualization, document upload, sources, and agent trace.

18. **`static/css/style.css`** — Add styling to make the application look like a professional enterprise AI product.

19. **`static/js/app.js`** — Connect the frontend with FastAPI and display answers, citations, source routes, execution traces, and upload results dynamically.

20. **`run.py`** — Create the final application entry point to start the FastAPI server.

21. **`evaluate_rag.py`** — Compare Basic RAG and Advanced RAG with RAGAS.

22. **`app/services/run_log.py` and `inspect_question.py`** — Save every run with its retrieved evidence, and print a full report for one question.
