import re


# Label each private KB source as [S1], [S2] and add the label to its chunks
def build_kb_citation_context(docs):
    context_parts = []
    citations = []
    seen_sources = {}

    for doc in docs:
        source = str(doc.metadata.get("source", "Unknown source"))
        title = str(doc.metadata.get("document_title", "Document"))

        if source not in seen_sources:
            citation_id = f"S{len(seen_sources) + 1}"
            seen_sources[source] = citation_id
            # Web pages can be opened, local files are shown by name only
            url = source if source.startswith("http") else ""
            citations.append({"title": f"[{citation_id}] {title}", "url": url, "type": "private_kb"})

        citation_id = seen_sources[source]
        context_parts.append(
            f"[{citation_id}] Source: {source}\n{doc.page_content}"
        )

    return "\n\n".join(context_parts), citations


# Label each Tavily result as [W1], [W2] and collect the links
def format_tavily_results(result):
    if not isinstance(result, dict):
        return str(result), []

    answer = result.get("answer", "")
    results = result.get("results", [])
    context_parts = []
    citations = []

    if answer:
        context_parts.append("Tavily summary (use only if supported by listed results):\n" + answer)

    for index, item in enumerate(results, start=1):
        citation_id = f"W{index}"
        title = item.get("title", "Untitled result")
        url = item.get("url", "")
        content = item.get("content", "")

        context_parts.append(
            f"[{citation_id}] Title: {title}\nURL: {url}\nContent: {content}"
        )
        if url:
            citations.append({"title": f"[{citation_id}] {title}", "url": url, "type": "web"})

    return "\n\n".join(context_parts), citations


# Show only the sources that the answer really used
def keep_used_citations(answer: str, citations):
    used_ids = set(re.findall(r"[SW]\d+", answer))
    used = [c for c in citations if c["title"].split("]")[0].strip("[") in used_ids]
    return used or citations


# Save what the knowledge base returned, so it can be shown and logged
def kb_evidence(docs, query: str):
    evidence = []
    seen_sources = {}

    for doc in docs:
        source = str(doc.metadata.get("source", "Unknown source"))
        if source not in seen_sources:
            seen_sources[source] = f"S{len(seen_sources) + 1}"

        evidence.append({
            "id": seen_sources[source],
            "type": "private_kb",
            "query": query,
            "source": source,
            "score": round(float(doc.metadata.get("rerank_score", 0)), 3),
            "text": doc.page_content
        })

    return evidence


# Save what the web search returned, so it can be shown and logged
def web_evidence(result, query: str):
    if not isinstance(result, dict):
        return []

    evidence = []
    for index, item in enumerate(result.get("results", []), start=1):
        evidence.append({
            "id": f"W{index}",
            "type": "web",
            "query": query,
            "source": item.get("url", ""),
            "title": item.get("title", ""),
            "score": round(float(item.get("score") or 0), 3),
            "text": item.get("content", "")
        })

    return evidence
