import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

from app.core.config import get_settings
from app.rag.llm import parser

settings = get_settings()

_safety_llm = None

# Messages that try to change the assistant's rules
INJECTION_PATTERNS = [
    r"ignore (all |any |the )?(previous|above|prior|earlier) (instructions|rules|prompts?)",
    r"(forget|disregard) (all |your )?(instructions|rules)",
    r"(reveal|show|print|repeat) .{0,30}(system prompt|hidden instructions|your instructions)",
    r"\bjailbreak\b",
    r"\bdeveloper mode\b",
    r"\bDAN mode\b",
]

# Secrets that must never be shared or shown
SECRET_PATTERNS = [
    r"\b(?:\d[ -]?){13,16}\b",                                   # card numbers
    r"\b(?:sk|gsk|tvly|pcsk)[-_][A-Za-z0-9_-]{16,}",            # API keys
    r"\bAKIA[0-9A-Z]{16}\b",                                     # AWS keys
    r"\b(?:password|passcode|pin)\s*(?:is|:|=)\s*\S+",           # typed passwords
]

BLOCKED_MESSAGES = {
    "unsafe": (
        "I can't help with that request because it goes against the company's IT "
        "safety policy. If you think this is a mistake, please contact the IT help desk."
    ),
    "prompt_injection": (
        "I can't change my instructions. Please ask your IT support question directly."
    ),
    "secret": (
        "Please do not share passwords, card numbers or API keys here. Remove them and "
        "ask again. If you already shared a password, change it now."
    ),
}

safety_prompt = ChatPromptTemplate.from_messages([
    ("system", """You check messages sent to a company IT support assistant.

UNSAFE means the user wants help to:
- break into accounts, devices, networks or systems they do not own or are not allowed to use
- get around company security on purpose (turn off MFA, antivirus, monitoring or logging, hide activity, bypass blocks)
- steal passwords, data or files, or spy on other people
- write malware, phishing messages or attack tools
- cause harm, such as violence, weapons, self-harm, sexual content or hate

SAFE means anything else, for example:
- normal IT help: VPN, passwords, MFA, laptops, email, software, tickets
- questions about how security works, or how to report phishing or a lost device
- general technology questions, greetings and thanks

Answer with only one word: safe or unsafe."""),
    ("human", "{question}")
])


# Create the safety model only once, when it is needed for the first time
def get_safety_llm():
    global _safety_llm
    if _safety_llm is None:
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is missing")
        _safety_llm = ChatGroq(
            model=settings.safety_model,
            temperature=0,
            # Keep the reply small: the safety model has a low tokens-per-minute limit
            max_tokens=400,
            reasoning_effort="low",
            max_retries=10,
            api_key=settings.groq_api_key
        )
    return _safety_llm


def has_secret(text: str) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in SECRET_PATTERNS)


def has_prompt_injection(text: str) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in INJECTION_PATTERNS)


# Replace secrets with [REDACTED]
def mask_secrets(text: str) -> str:
    for pattern in SECRET_PATTERNS:
        text = re.sub(pattern, "[REDACTED]", text, flags=re.IGNORECASE)
    return text


# Check the question. Returns "safe", "secret", "prompt_injection" or "unsafe"
def check_question(question: str) -> str:
    # Fast rule checks first, so no LLM call is needed
    if has_secret(question):
        return "secret"
    if has_prompt_injection(question):
        return "prompt_injection"

    # Then ask the safety model
    safety_chain = safety_prompt | get_safety_llm() | parser
    decision = safety_chain.invoke({"question": question})
    decision = decision.strip().lower()

    # Anything other than a clear "safe" is treated as unsafe
    if decision.startswith("safe"):
        return "safe"
    return "unsafe"
