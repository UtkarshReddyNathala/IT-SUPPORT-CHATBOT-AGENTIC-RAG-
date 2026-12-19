from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch

from app.core.config import get_settings

settings = get_settings()

parser = StrOutputParser()

_llm = None
_web_search = None


# Create the LLM only once, when it is needed for the first time
def get_llm():
    global _llm
    if _llm is None:
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is missing")
        _llm = ChatGroq(
            model=settings.groq_model,
            temperature=0,
            max_tokens=4096,
            max_retries=10,
            api_key=settings.groq_api_key
        )
    return _llm


# Create the web search tool only once, when it is needed for the first time
def get_web_search():
    global _web_search
    if _web_search is None:
        if not settings.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY is missing")
        _web_search = TavilySearch(
            tavily_api_key=settings.tavily_api_key,
            max_results=5,
            topic="general",
            include_answer=True,
            include_raw_content=False
        )
    return _web_search
