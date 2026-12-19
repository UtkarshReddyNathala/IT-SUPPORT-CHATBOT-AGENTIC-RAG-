from collections import defaultdict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from sentence_transformers import CrossEncoder

from app.core.config import get_settings
from app.rag.llm import get_llm, parser
from app.rag.vectorstore import get_bm25_retriever, get_semantic_retriever, get_parent_store

settings = get_settings()

_reranker = None

multi_query_prompt = ChatPromptTemplate.from_template(
    """Generate three different search queries for the user's question.
Keep the same intent. Use different wording and useful keywords.
Return only the queries, one per line. Do not answer the question.

Question: {question}"""
)


# Load the cross-encoder only once
def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(settings.reranker_model)
    return _reranker


# Combine results from different retrievers and rank the most relevant documents
def reciprocal_rank_fusion(result_lists, k=60):
    scores = defaultdict(float)
    documents = {}

    for result_list in result_lists:
        for rank, doc in enumerate(result_list, start=1):
            doc_id = doc.metadata["child_id"]
            scores[doc_id] += 1 / (k + rank)
            documents[doc_id] = doc

    ranked_ids = sorted(scores, key=scores.get, reverse=True)
    return [documents[doc_id] for doc_id in ranked_ids]


# Generate different versions of the user's question for better searching
def generate_search_queries(question: str, callbacks=None):
    multi_query_chain = multi_query_prompt | get_llm() | parser
    response = multi_query_chain.invoke(
        {"question": question},
        config={"callbacks": callbacks} if callbacks else None
    )
    queries = [line.strip(" -0123456789.\t") for line in response.split("\n")]
    queries = [query for query in queries if query]

    # Include the original question along with the generated questions
    return [question] + queries[:3]


# Search using all questions and select the most relevant parent chunks
# Returns the parent chunks, and the steps to show in the agent trace
def advanced_retrieve(question: str, callbacks=None):
    bm25_retriever = get_bm25_retriever()
    semantic_retriever = get_semantic_retriever()
    parent_store = get_parent_store()

    if bm25_retriever is None:
        return [], ["Private KB is empty"]

    queries = generate_search_queries(question, callbacks=callbacks)

    # Search using both BM25 and semantic search for every question
    all_ranked_lists = []
    for query in queries:
        all_ranked_lists.append(bm25_retriever.invoke(query))
        all_ranked_lists.append(semantic_retriever.invoke(query))

    # Combine all search results and keep the top child chunks
    fused_child_docs = reciprocal_rank_fusion(all_ranked_lists)
    candidate_child_docs = fused_child_docs[:settings.candidate_k]

    # Rerank the child chunks based on how well they match the original question
    pairs = [
        (question, doc.page_content)
        for doc in candidate_child_docs
    ]
    scores = get_reranker().predict(pairs)

    ranked_children = sorted(
        zip(candidate_child_docs, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    # Select the best parent chunks linked to the child chunks
    selected_parents = []
    seen_parent_ids = set()

    for child, score in ranked_children:
        parent_id = child.metadata["parent_id"]
        if parent_id in parent_store and parent_id not in seen_parent_ids:
            parent = parent_store[parent_id]
            selected_parents.append(
                Document(
                    page_content=parent.page_content,
                    metadata={**parent.metadata, "rerank_score": float(score)}
                )
            )
            seen_parent_ids.add(parent_id)

        if len(selected_parents) >= settings.final_parent_k:
            break

    steps = [
        f"Multi-query → {len(queries)} search queries",
        f"Hybrid search (BM25 + semantic) + RRF → {len(candidate_child_docs)} child chunks",
        f"Cross-encoder rerank → {len(selected_parents)} parent chunks",
    ]
    return selected_parents, steps
