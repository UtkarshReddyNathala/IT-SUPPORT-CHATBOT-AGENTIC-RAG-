# Compare Basic RAG and Advanced RAG with RAGAS on the same questions
from pathlib import Path
from time import perf_counter

import pandas as pd
from datasets import Dataset
from langchain_chroma import Chroma
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ragas import evaluate, RunConfig
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall

from app.core.config import get_settings
from app.rag.citations import build_kb_citation_context
from app.rag.llm import get_llm, parser
from app.rag.retriever import advanced_retrieve
from app.rag.vectorstore import get_embeddings
from app.rag.workflow import kb_answer_prompt
from app.services.ingestion import load_file, SUPPORTED

settings = get_settings()

evaluation_questions = [
    {
        "question": "How do I connect to the company VPN when working from home?",
        "ground_truth": "Install the NovaSecure VPN client from the internal Software Portal. Sign in with your company email and password, complete MFA, and select the closest corporate gateway. If the connection fails, confirm internet connectivity, restart the client, and try another corporate gateway. If the problem remains, open an IT ticket with a screenshot of the error."
    },
    {
        "question": "What is the company password reset policy?",
        "ground_truth": "Company passwords must be at least 14 characters. Employees should use the self-service identity portal for normal password resets. After five failed login attempts, the account may be temporarily locked. If self-service recovery fails, contact the IT Service Desk. Employees must never share passwords or MFA codes with support personnel."
    },
    {
        "question": "What do the ticket priority levels P1, P2, P3 and P4 mean?",
        "ground_truth": "P1 is a company-wide outage or critical security incident. P2 is a major team blocked with no workaround. P3 is an individual user blocked or degraded with limited workaround. P4 is a standard request, information request, or low-impact issue."
    }
]

basic_answer_prompt = ChatPromptTemplate.from_template(
    """You are a helpful technical assistant.

Answer the question using ONLY the context below.
- Give a clear, simple answer.
- Do not add facts that are not in the context.
- Add inline citations such as [S1] to factual statements.
- Use only the citation IDs provided in the context.

Question:
{question}

Context:
{context}"""
)


# Count how many times the LLM is called
class LLMCallCounter(BaseCallbackHandler):
    def __init__(self):
        self.calls = 0

    def on_chat_model_start(
        self, serialized, messages, *, run_id, parent_run_id=None, **kwargs
    ):
        self.calls += 1


# Basic RAG: normal chunks and semantic search only
def create_basic_retriever():
    raw_docs = []
    for path in sorted(Path(settings.sample_kb_dir).iterdir()):
        if path.suffix.lower() in SUPPORTED:
            raw_docs.extend(load_file(path))

    basic_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )
    basic_chunks = basic_splitter.split_documents(raw_docs)

    basic_vectorstore = Chroma.from_documents(
        documents=basic_chunks,
        embedding=get_embeddings(),
        collection_name="basic_rag_chunks_v1"
    )
    return basic_vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )


# Answer every question with one pipeline, and save the answers, contexts, LLM calls and time
def run_pipeline(retrieve, answer_prompt):
    evaluation_rows = []
    run_metrics = []
    answer_chain = answer_prompt | get_llm() | parser

    for item in evaluation_questions:
        call_counter = LLMCallCounter()
        start_time = perf_counter()

        docs = retrieve(item["question"], call_counter)
        context, citations = build_kb_citation_context(docs)

        answer = answer_chain.invoke(
            {"question": item["question"], "context": context},
            config={"callbacks": [call_counter]}
        )

        run_metrics.append({
            "llm_calls": call_counter.calls,
            "latency_seconds": perf_counter() - start_time
        })
        evaluation_rows.append({
            "question": item["question"],
            "answer": answer,
            "contexts": [doc.page_content for doc in docs] or ["No evidence retrieved."],
            "ground_truth": item["ground_truth"]
        })

    return evaluation_rows, pd.DataFrame(run_metrics)


# Score the answers with the four RAGAS metrics
def score_answers(evaluation_rows):
    # Groq gives only one answer per request
    answer_relevancy.strictness = 1

    results = evaluate(
        dataset=Dataset.from_list(evaluation_rows),
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=LangchainLLMWrapper(get_llm()),
        embeddings=LangchainEmbeddingsWrapper(get_embeddings()),
        run_config=RunConfig(timeout=900, max_workers=1)
    )
    return results.to_pandas()


if __name__ == "__main__":
    basic_retriever = create_basic_retriever()

    basic_rows, basic_metrics = run_pipeline(
        lambda question, counter: basic_retriever.invoke(question),
        basic_answer_prompt
    )
    advanced_rows, advanced_metrics = run_pipeline(
        lambda question, counter: advanced_retrieve(question, callbacks=[counter])[0],
        kb_answer_prompt
    )

    basic_scores = score_answers(basic_rows)
    advanced_scores = score_answers(advanced_rows)

    comparison_rows = []
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        comparison_rows.append({
            "Metric": metric,
            "Basic RAG": basic_scores[metric].mean(),
            "Advanced RAG": advanced_scores[metric].mean()
        })
    for metric in ["llm_calls", "latency_seconds"]:
        comparison_rows.append({
            "Metric": f"average {metric}",
            "Basic RAG": basic_metrics[metric].mean(),
            "Advanced RAG": advanced_metrics[metric].mean()
        })

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df["Difference"] = comparison_df["Advanced RAG"] - comparison_df["Basic RAG"]

    output_path = Path("data/evaluation_results.csv")
    comparison_df.round(3).to_csv(output_path, index=False)
    print(comparison_df.round(3).to_string(index=False))
    print("Saved to", output_path)
