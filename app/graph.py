from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.config import get_llm, get_settings
from app.ingestion import get_vector_store, load_repo_tree


class RepoRAGState(TypedDict):
    """Shared state passed across every node in the LangGraph workflow."""

    repo_id: str
    question: str
    mode: str
    intent: str
    file_tree: str
    context: str
    sources: list[str]
    answer: str


def _extract_text(content) -> str:
    """Normalize LLM message content to a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _format_docs(docs) -> tuple[str, list[str]]:
    """Format retrieved ChromaDB chunks and deduplicate source paths."""
    formatted = []
    sources: list[str] = []

    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        if source not in sources:
            sources.append(source)
        formatted.append(f"--- [{source}] ---\n{doc.page_content}")

    return "\n\n".join(formatted), sources


def classify_intent(state: RepoRAGState) -> dict:
    """Node 1: Decide whether the user wants a summary, pipeline, error fix, or Q&A."""
    mode = state.get("mode", "auto")
    if mode in {"summary", "pipeline", "error", "qa"}:
        return {"intent": mode}

    llm = get_llm()
    prompt = [
        SystemMessage(
            content=(
                "Classify the user's request about a GitHub codebase into exactly ONE word:\n"
                "- summary  : asking what the project does, overview, tech stack, or main features\n"
                "- pipeline : asking how the project flows, architecture, data/execution pipeline, or how files connect\n"
                "- error    : pasting an error, traceback, exception, build failure, or asking how to fix a bug\n"
                "- qa       : any other specific question about the code\n"
                "Reply with ONLY one of: summary, pipeline, error, qa."
            )
        ),
        HumanMessage(content=state["question"]),
    ]
    raw = _extract_text(llm.invoke(prompt).content).strip().lower()

    if "error" in raw:
        intent = "error"
    elif "pipeline" in raw:
        intent = "pipeline"
    elif "summary" in raw:
        intent = "summary"
    else:
        intent = "qa"

    return {"intent": intent}


def retrieve_context(state: RepoRAGState) -> dict:
    """Node 2: Retrieve relevant code chunks from ChromaDB + the repo file tree."""
    settings = get_settings()
    intent = state["intent"]

    # Tailor retrieval query and k per intent so context is focused
    if intent == "summary":
        search_query = "README project overview purpose features tech stack setup"
        k = settings.top_k
    elif intent == "pipeline":
        search_query = "main entry point pipeline workflow architecture data flow routing"
        k = settings.top_k + 2
    elif intent == "error":
        search_query = state["question"]
        k = settings.top_k + 2
    else:
        search_query = state["question"]
        k = settings.top_k

    vector_store = get_vector_store()
    docs = vector_store.similarity_search(
        search_query,
        k=k,
        filter={"repo_id": state["repo_id"]},
    )

    context, sources = _format_docs(docs)
    file_tree = load_repo_tree(state["repo_id"])

    return {"context": context, "sources": sources, "file_tree": file_tree}


def generate_summary(state: RepoRAGState) -> dict:
    """Node 3a: Generate a clear, fresher-friendly summary of the repository."""
    llm = get_llm()
    prompt = [
        SystemMessage(
            content=(
                "You are a helpful senior engineer explaining a GitHub repository. "
                "Answer ONLY using the provided repository file tree and code excerpts. "
                "Structure your response with these short markdown sections:\n"
                "## What This Project Does\n"
                "## Tech Stack\n"
                "## Key Files & Folders\n"
                "## How to Run Locally\n"
                "If something is not visible in the context, say so clearly instead of guessing."
            )
        ),
        HumanMessage(
            content=(
                f"Repository File Tree:\n{state['file_tree']}\n\n"
                f"Retrieved Code/Docs:\n{state['context']}\n\n"
                f"User Request: {state['question']}"
            )
        ),
    ]
    answer = _extract_text(llm.invoke(prompt).content)
    return {"answer": answer}


def explain_pipeline(state: RepoRAGState) -> dict:
    """Node 3b: Explain the step-by-step execution and data pipeline of the repo."""
    llm = get_llm()
    prompt = [
        SystemMessage(
            content=(
                "You are a software architect explaining a project's pipeline and architecture. "
                "Base every claim strictly on the provided file tree and code excerpts. "
                "Structure your response with:\n"
                "## High-Level Flow (ASCII diagram)\n"
                "## Step-by-Step Pipeline\n"
                "## Entry Points & Key Connections\n"
                "Mention exact file paths and function names when present."
            )
        ),
        HumanMessage(
            content=(
                f"Repository File Tree:\n{state['file_tree']}\n\n"
                f"Retrieved Code/Docs:\n{state['context']}\n\n"
                f"User Request: {state['question']}"
            )
        ),
    ]
    answer = _extract_text(llm.invoke(prompt).content)
    return {"answer": answer}


def debug_error(state: RepoRAGState) -> dict:
    """Node 3c: Explain a runtime/setup error using repo context and suggest a fix."""
    llm = get_llm()
    prompt = [
        SystemMessage(
            content=(
                "You are a debugging assistant helping a developer fix an error while running "
                "the indexed GitHub repository. Use the provided code context to connect the "
                "error to the actual files. Structure your response with:\n"
                "## Root Cause (Simple Explanation)\n"
                "## Where It Happens\n"
                "## Step-by-Step Fix\n"
                "## Exact Commands / Code Changes\n"
                "If the exact cause is outside the repo code (e.g. missing .env, version mismatch, "
                "or missing system package), point that out clearly."
            )
        ),
        HumanMessage(
            content=(
                f"Repository File Tree:\n{state['file_tree']}\n\n"
                f"Relevant Repo Code:\n{state['context']}\n\n"
                f"Error / Question:\n{state['question']}"
            )
        ),
    ]
    answer = _extract_text(llm.invoke(prompt).content)
    return {"answer": answer}


def answer_question(state: RepoRAGState) -> dict:
    """Node 3d: Answer a general question about the indexed repository."""
    llm = get_llm()
    prompt = [
        SystemMessage(
            content=(
                "You are a concise coding assistant answering questions about a GitHub repository. "
                "Use ONLY the provided file tree and code excerpts. Cite exact file paths. "
                "If the answer is not in the retrieved context, say what else to check."
            )
        ),
        HumanMessage(
            content=(
                f"Repository File Tree:\n{state['file_tree']}\n\n"
                f"Retrieved Context:\n{state['context']}\n\n"
                f"Question: {state['question']}"
            )
        ),
    ]
    answer = _extract_text(llm.invoke(prompt).content)
    return {"answer": answer}


def route_by_intent(state: RepoRAGState) -> str:
    """Conditional edge router mapping classified intent to its handler node."""
    return state["intent"]


def build_rag_graph():
    """Compile the LangGraph workflow."""
    workflow = StateGraph(RepoRAGState)

    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("retrieve_context", retrieve_context)
    workflow.add_node("generate_summary", generate_summary)
    workflow.add_node("explain_pipeline", explain_pipeline)
    workflow.add_node("debug_error", debug_error)
    workflow.add_node("answer_question", answer_question)

    workflow.add_edge(START, "classify_intent")
    workflow.add_edge("classify_intent", "retrieve_context")
    workflow.add_conditional_edges(
        "retrieve_context",
        route_by_intent,
        {
            "summary": "generate_summary",
            "pipeline": "explain_pipeline",
            "error": "debug_error",
            "qa": "answer_question",
        },
    )

    workflow.add_edge("generate_summary", END)
    workflow.add_edge("explain_pipeline", END)
    workflow.add_edge("debug_error", END)
    workflow.add_edge("answer_question", END)

    return workflow.compile()


rag_graph = build_rag_graph()
