from typing import List, Optional

from rag_server.config import HISTORY_MAX_TURNS
from rag_server.retrieval import library_overview

SYSTEM = (
    "You are a concise assistant. Use ONLY the provided context and the prior "
    "conversation to answer. If the answer is not in the context, say you don't "
    "know. Cite sources as [n]."
)

SUMMARY_SYSTEM = (
    "You are a careful assistant that summarizes documents faithfully. "
    "Cover the main topics, requirements and key definitions. Do not invent content."
)

NO_CONTEXT_MSG = (
    "I don't have any context yet, or no documents matched your filters. "
    "Please ingest documents."
)
WEAK_MATCH_MSG = "I found only weak matches in the database based on your min_score threshold."


def build_prompt(question: str, docs: List[str], style: str = "default") -> str:
    ctx_lines = []
    for i, d in enumerate(docs, 1):
        ctx_lines.append(f"[{i}] {d}")
    ctx = "\n\n".join(ctx_lines)

    extra_style = ""
    if style == "bullets":
        extra_style = (
            "\nFormat the answer as concise bullet points. "
            "Always include citations like [1], [2] next to the bullet(s) they come from."
        )
    elif style == "json":
        extra_style = (
            "\nReturn your answer as JSON with keys: "
            "`answer` (string), `bullets` (array of short bullet strings), "
            "`citations` (array of integers referencing the context numbers). "
            "Do not include any additional text outside the JSON."
        )

    return (
        f"Context:\n{ctx}\n\n"
        f"Question: {question}\n\n"
        f"Answer (with citations like [1], [2]):{extra_style}"
    )


def build_messages(prompt: str, history: Optional[List[dict]]) -> List[dict]:
    msgs = [{"role": "system", "content": f"{SYSTEM}\n\n{library_overview()}"}]
    for m in (history or [])[-HISTORY_MAX_TURNS:]:
        role = m.get("role")
        content = m.get("content")
        if role in ("user", "assistant") and content:
            msgs.append({"role": role, "content": str(content)[:4000]})
    msgs.append({"role": "user", "content": prompt})
    return msgs