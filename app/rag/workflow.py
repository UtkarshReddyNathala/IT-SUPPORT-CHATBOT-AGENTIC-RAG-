from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END

from app.core.config import get_settings
from app.rag.guardrails import BLOCKED_MESSAGES, check_question, mask_secrets
from app.rag.citations import build_kb_citation_context, format_tavily_results, keep_used_citations, kb_evidence, web_evidence
from app.rag.llm import get_llm, get_web_search, parser
from app.rag.retriever import advanced_retrieve
from app.rag.state import AgentState

settings = get_settings()


# Add new steps to the trace shown in the UI
def add_trace(state: AgentState, *messages: str):
    return [*state.get("trace", []), *messages]


# Input guardrail: check the question before the agent uses it
def check_input_safety(state: AgentState) -> dict:
    result = check_question(state["question"])
    return {
        "safety_result": result,
        "trace": add_trace(state, f"Input guardrail → {'SAFE' if result == 'safe' else 'BLOCKED (' + result + ')'}")
    }


def decide_after_input_check(state: AgentState) -> str:
    if state["safety_result"] == "safe":
        return "route_question"
    return "blocked_response"


# Reply when the question is blocked
def blocked_response(state: AgentState) -> dict:
    return {
        "answer": BLOCKED_MESSAGES[state["safety_result"]],
        "source_used": "blocked",
        "citations": [],
        "trace": add_trace(state, "Stopped → blocked by guardrail")
    }


# Output guardrail: hide any secrets before the answer is shown
def check_output_safety(state: AgentState) -> dict:
    safe_answer = mask_secrets(state["answer"])
    changed = safe_answer != state["answer"]
    return {
        "answer": safe_answer,
        "trace": add_trace(state, f"Output guardrail → {'SECRETS MASKED' if changed else 'PASSED'}")
    }


# Node 1: route the question
router_prompt = ChatPromptTemplate.from_template(
    """You are a router for an Agentic RAG assistant.

Route to "kb" if the question needs information from the knowledge base.
Route to "direct" only for greetings, thanks, or simple conversation.

Return only one word: kb or direct.

Question: {question}"""
)


def route_question(state: AgentState) -> dict:
    router_chain = router_prompt | get_llm() | parser
    decision = router_chain.invoke({"question": state["question"]})
    decision = decision.strip().lower()
    route = "kb" if "kb" in decision else "direct"

    return {
        "current_query": state["question"],
        "source_used": route,
        "trace": add_trace(state, f"Router → {route.upper()}")
    }


def route_after_router(state: AgentState) -> str:
    if state["source_used"] == "kb":
        return "retrieve_kb"
    return "direct_answer"


# Node 2: retrieve from the private KB
def retrieve_kb(state: AgentState) -> dict:
    docs, steps = advanced_retrieve(state["current_query"])
    return {
        "kb_docs": docs,
        "evidence": [*state.get("evidence", []), *kb_evidence(docs, state["current_query"])],
        "trace": add_trace(state, *steps)
    }


# Node 3: grade the private KB evidence
kb_grade_prompt = ChatPromptTemplate.from_template(
    """You are an evidence grader.

Question:
{question}

Private KB evidence:
{context}

Can this evidence answer the question?
Return good if it is relevant and sufficient.
Return partial if it covers the same company topic but does not contain the exact detail asked for
(for example a company rule, number or time that is not written in the evidence).
Return weak if it is not about the question's topic.
Return only one word: good, partial or weak."""
)


def grade_kb_evidence(state: AgentState) -> dict:
    context, citations = build_kb_citation_context(state["kb_docs"])

    kb_grade_chain = kb_grade_prompt | get_llm() | parser
    grade = kb_grade_chain.invoke({
        "question": state["question"],
        "context": context
    })
    grade = grade.strip().lower()
    if "good" in grade:
        grade = "good"
    elif "partial" in grade:
        grade = "partial"
    else:
        grade = "weak"

    return {
        "kb_grade": grade,
        "trace": add_trace(state, f"KB evidence grade → {grade.upper()}")
    }


def decide_after_kb_grade(state: AgentState) -> str:
    if state["kb_grade"] == "good":
        return "generate_from_kb"
    if state["kb_grade"] == "partial":
        return "generate_partial_from_kb"
    return "search_web"


# Node 4: search the web with Tavily
def search_web(state: AgentState) -> dict:
    result = get_web_search().invoke({"query": state["current_query"]})
    web_text, citations = format_tavily_results(result)

    return {
        "web_results": web_text,
        "citations": citations,
        "evidence": [*state.get("evidence", []), *web_evidence(result, state["current_query"])],
        "source_used": "web",
        "trace": add_trace(state, "Web fallback → Tavily search")
    }


# Node 5: grade the web evidence
web_grade_prompt = ChatPromptTemplate.from_template(
    """You are an evidence grader.

Question:
{question}

Web search evidence:
{web_results}

Can this evidence answer the question?
Return good if it is relevant and sufficient.
Return weak if it is irrelevant, incomplete, or insufficient.
Return only one word: good or weak."""
)


def grade_web_evidence(state: AgentState) -> dict:
    web_grade_chain = web_grade_prompt | get_llm() | parser
    grade = web_grade_chain.invoke({
        "question": state["question"],
        "web_results": state["web_results"]
    })
    grade = grade.strip().lower()
    grade = "good" if "good" in grade else "weak"

    return {
        "web_grade": grade,
        "trace": add_trace(state, f"Web evidence grade → {grade.upper()}")
    }


def decide_after_web_grade(state: AgentState) -> str:
    if state["web_grade"] == "good":
        return "generate_from_web"
    if state["retry_count"] < settings.max_retries:
        return "rewrite_query"
    return "answer_insufficient"


# Node 6: rewrite the query
rewrite_prompt = ChatPromptTemplate.from_template(
    """Rewrite the question for better document retrieval and web search.

Rules:
- Preserve the original intent.
- Make the query specific and search-friendly.
- Do not answer the question.
- Return only the rewritten query.

Original question: {question}"""
)


def rewrite_query(state: AgentState) -> dict:
    rewrite_chain = rewrite_prompt | get_llm() | parser
    rewritten = rewrite_chain.invoke({"question": state["question"]}).strip()

    return {
        "current_query": rewritten,
        "retry_count": state["retry_count"] + 1,
        "trace": add_trace(state, f"Query rewrite → {rewritten}")
    }


# Node 7: generate an answer from the private KB with citations
kb_answer_prompt = ChatPromptTemplate.from_template(
    """You are a technical instructor.

Answer using ONLY the private KB context.

Rules:
- Give a clear, beginner-friendly answer.
- Do not invent unsupported details.
- Add inline citations such as [S1] or [S2] to factual statements.
- Use only citation IDs that appear in the supplied context.
- If a statement has no supporting source, do not include it.
- Do not create a source list; the application adds it separately.

Question:
{question}

Private KB context:
{context}"""
)


def generate_from_kb(state: AgentState) -> dict:
    context, citations = build_kb_citation_context(state["kb_docs"])

    kb_answer_chain = kb_answer_prompt | get_llm() | parser
    answer = kb_answer_chain.invoke({
        "question": state["question"],
        "context": context
    })

    return {
        "answer": answer,
        "source_used": "private_kb",
        "citations": keep_used_citations(answer, citations),
        "trace": add_trace(state, "Answer generation → PRIVATE KB")
    }


# Node 7b: the company documents cover the topic but miss the exact detail
partial_answer_prompt = ChatPromptTemplate.from_template(
    """You are a technical instructor.

The private KB covers this topic but does not contain everything the question asks for.

Rules:
- First answer the parts that the private KB context supports, with citations such as [S1].
- Then say clearly which detail is not written in the company documents.
- Do not guess the missing detail and do not use outside knowledge for it.
- Do not give any number, time or rule that is not in the context.
- Tell the user to confirm the missing detail with the IT Service Desk.
- Do not create a source list; the application adds it separately.

Question:
{question}

Private KB context:
{context}"""
)


def generate_partial_from_kb(state: AgentState) -> dict:
    context, citations = build_kb_citation_context(state["kb_docs"])

    partial_answer_chain = partial_answer_prompt | get_llm() | parser
    answer = partial_answer_chain.invoke({
        "question": state["question"],
        "context": context
    })

    return {
        "answer": answer,
        "source_used": "private_kb_partial",
        "citations": keep_used_citations(answer, citations),
        "trace": add_trace(state, "Answer generation → PRIVATE KB (PARTIAL)")
    }


# Node 8: generate an answer from web search with citations
web_answer_prompt = ChatPromptTemplate.from_template(
    """You are a technical instructor.

The private knowledge base was insufficient. Answer using ONLY the web search evidence below.

Rules:
- Give a clear, beginner-friendly answer.
- Do not invent unsupported details.
- Say that this is external web information and may need IT validation before changing company-managed systems.
- Add inline citations such as [W1] or [W2] to factual statements.
- Use only citation IDs that appear in the supplied context.
- Do not create a source list; the application adds it separately.

Question:
{question}

Web search evidence:
{web_context}"""
)


def generate_from_web(state: AgentState) -> dict:
    web_answer_chain = web_answer_prompt | get_llm() | parser
    answer = web_answer_chain.invoke({
        "question": state["question"],
        "web_context": state["web_results"]
    })

    return {
        "answer": answer,
        "source_used": "web_search",
        "citations": keep_used_citations(answer, state["citations"]),
        "trace": add_trace(state, "Answer generation → WEB SEARCH")
    }


# Node 9: answer greetings and simple chat directly
direct_prompt = ChatPromptTemplate.from_template(
    "Respond briefly and naturally to this message: {question}"
)


def direct_answer(state: AgentState) -> dict:
    direct_chain = direct_prompt | get_llm() | parser
    answer = direct_chain.invoke({"question": state["question"]})

    return {
        "answer": answer,
        "source_used": "direct",
        "trace": add_trace(state, "Direct response → no retrieval")
    }


# Node 10: stop safely when there is not enough evidence
def answer_insufficient(state: AgentState) -> dict:
    answer = (
        "I could not find enough reliable evidence in the private knowledge base "
        "or web search results to answer this confidently. Please contact the "
        "IT help desk or rephrase the question."
    )
    return {
        "answer": answer,
        "source_used": "insufficient_evidence",
        "citations": [],
        "trace": add_trace(state, "Stopped → insufficient reliable evidence")
    }


# Connect the nodes to build the complete workflow
workflow = StateGraph(AgentState)

workflow.add_node("check_input_safety", check_input_safety)
workflow.add_node("blocked_response", blocked_response)
workflow.add_node("check_output_safety", check_output_safety)
workflow.add_node("route_question", route_question)
workflow.add_node("retrieve_kb", retrieve_kb)
workflow.add_node("grade_kb_evidence", grade_kb_evidence)
workflow.add_node("search_web", search_web)
workflow.add_node("grade_web_evidence", grade_web_evidence)
workflow.add_node("rewrite_query", rewrite_query)
workflow.add_node("generate_from_kb", generate_from_kb)
workflow.add_node("generate_partial_from_kb", generate_partial_from_kb)
workflow.add_node("generate_from_web", generate_from_web)
workflow.add_node("direct_answer", direct_answer)
workflow.add_node("answer_insufficient", answer_insufficient)

workflow.add_edge(START, "check_input_safety")

workflow.add_conditional_edges(
    "check_input_safety",
    decide_after_input_check,
    {
        "route_question": "route_question",
        "blocked_response": "blocked_response"
    }
)

workflow.add_conditional_edges(
    "route_question",
    route_after_router,
    {
        "retrieve_kb": "retrieve_kb",
        "direct_answer": "direct_answer"
    }
)

workflow.add_edge("retrieve_kb", "grade_kb_evidence")

workflow.add_conditional_edges(
    "grade_kb_evidence",
    decide_after_kb_grade,
    {
        "generate_from_kb": "generate_from_kb",
        "generate_partial_from_kb": "generate_partial_from_kb",
        "search_web": "search_web"
    }
)

workflow.add_edge("search_web", "grade_web_evidence")

workflow.add_conditional_edges(
    "grade_web_evidence",
    decide_after_web_grade,
    {
        "generate_from_web": "generate_from_web",
        "rewrite_query": "rewrite_query",
        "answer_insufficient": "answer_insufficient"
    }
)

workflow.add_edge("rewrite_query", "retrieve_kb")

workflow.add_edge("generate_from_kb", "check_output_safety")
workflow.add_edge("generate_partial_from_kb", "check_output_safety")
workflow.add_edge("generate_from_web", "check_output_safety")
workflow.add_edge("direct_answer", "check_output_safety")
workflow.add_edge("check_output_safety", END)
workflow.add_edge("blocked_response", END)
workflow.add_edge("answer_insufficient", END)

agent_graph = workflow.compile()


# Run the full graph for one question
def ask(question: str):
    initial_state: AgentState = {
        "question": question,
        "current_query": question,
        "kb_docs": [],
        "web_results": "",
        "kb_grade": "",
        "web_grade": "",
        "answer": "",
        "source_used": "",
        "retry_count": 0,
        "safety_result": "",
        "trace": [],
        "citations": [],
        "evidence": []
    }
    return agent_graph.invoke(initial_state)
