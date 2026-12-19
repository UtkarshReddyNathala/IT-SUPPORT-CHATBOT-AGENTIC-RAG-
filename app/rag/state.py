from typing import List
from typing_extensions import TypedDict
from langchain_core.documents import Document


# Data that is shared between all the nodes of the graph
class AgentState(TypedDict):
    question: str
    current_query: str
    kb_docs: List[Document]
    web_results: str
    kb_grade: str
    web_grade: str
    answer: str
    source_used: str
    retry_count: int
    safety_result: str
    trace: List[str]
    citations: List[dict]
    evidence: List[dict]
