import streamlit as st

from app.config import get_settings
from app.graph import rag_graph
from app.ingestion import delete_repo, ingest_github_repo, list_repos

st.set_page_config(
    page_title="GitHub Repo RAG Assistant",
    page_icon="📦",
    layout="wide",
)


def active_model_label() -> str:
    """Return 'provider · model' for the sidebar status badge."""
    settings = get_settings()
    if settings.provider == "gemini":
        model = settings.gemini_model
    elif settings.provider in {"ollama", "ollama_hf"}:
        model = settings.ollama_model
    else:
        model = settings.openai_model
    return f"{settings.provider} · {model}"


def ask_repo(repo_id: str, question: str, mode: str) -> None:
    """Run the LangGraph workflow and append the exchange to chat history."""
    history = st.session_state.messages.setdefault(repo_id, [])
    history.append({"role": "user", "content": question})

    with st.spinner("Thinking..."):
        try:
            result = rag_graph.invoke(
                {
                    "repo_id": repo_id,
                    "question": question,
                    "mode": mode,
                    "intent": "",
                    "file_tree": "",
                    "context": "",
                    "sources": [],
                    "answer": "",
                }
            )
            history.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "intent": result["intent"],
                    "sources": result["sources"],
                }
            )
        except Exception as exc:
            history.append(
                {
                    "role": "assistant",
                    "content": f"**Error:** {exc}",
                    "intent": "error",
                    "sources": [],
                }
            )


# Initialize session state
st.session_state.setdefault("messages", {})
st.session_state.setdefault("selected_repo_id", None)

# --- Sidebar: Status, Ingest, and Repo List ---
with st.sidebar:
    st.title("GitHub Repo RAG")
    st.success(active_model_label())

    st.subheader("Ingest a Repository")
    repo_url = st.text_input(
        "Public GitHub URL",
        placeholder="https://github.com/owner/repo",
    )
    if st.button("Ingest Repo", type="primary", use_container_width=True):
        if not repo_url.strip():
            st.warning("Please enter a GitHub repository URL.")
        else:
            with st.spinner("Cloning, chunking, and embedding repo..."):
                try:
                    info = ingest_github_repo(repo_url)
                    st.session_state.selected_repo_id = info["repo_id"]
                    st.success(
                        f"Indexed **{info['name']}** ({info['chunk_count']} chunks)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

    st.divider()
    st.subheader("Indexed Repositories")

    repos = list_repos()
    if not repos:
        st.caption("No repositories indexed yet.")
        st.session_state.selected_repo_id = None
    else:
        repo_map = {r["repo_id"]: r for r in repos}
        if st.session_state.selected_repo_id not in repo_map:
            st.session_state.selected_repo_id = repos[0]["repo_id"]

        repo_ids = list(repo_map.keys())
        default_idx = repo_ids.index(st.session_state.selected_repo_id)

        selected_id = st.radio(
            "Select a repo",
            options=repo_ids,
            index=default_idx,
            format_func=lambda rid: (
                f"{repo_map[rid]['name']} ({repo_map[rid]['provider']})"
            ),
            label_visibility="collapsed",
        )
        st.session_state.selected_repo_id = selected_id

        active = repo_map[selected_id]
        st.caption(
            f"{active['file_count']} files · {active['chunk_count']} chunks · {active['provider']}"
        )

        if st.button("Delete Selected Repo", use_container_width=True):
            delete_repo(selected_id)
            st.session_state.messages.pop(selected_id, None)
            st.session_state.selected_repo_id = None
            st.rerun()

# --- Main Area: Chat Interface ---
selected_id = st.session_state.selected_repo_id
if not selected_id:
    st.header("Welcome to GitHub Repo RAG Assistant")
    st.info(
        "Paste a public GitHub repository URL in the sidebar and click **Ingest Repo** to start."
    )
    st.stop()

active_repo = {r["repo_id"]: r for r in list_repos()}.get(selected_id)
if not active_repo:
    st.rerun()

col_title, col_mode = st.columns([3, 1])
with col_title:
    st.header(active_repo["name"])
    st.caption(active_repo["url"])
with col_mode:
    mode = st.selectbox(
        "Mode",
        options=["auto", "summary", "pipeline", "error", "qa"],
        index=0,
        help="Leave on 'auto' to let LangGraph classify your question.",
    )

# Quick action buttons
qcol1, qcol2, qcol3 = st.columns([1, 1, 2])
with qcol1:
    if st.button("Summarize Project", use_container_width=True):
        ask_repo(selected_id, "Give me a summary of this repository.", "summary")
        st.rerun()
with qcol2:
    if st.button("Explain Pipeline", use_container_width=True):
        ask_repo(
            selected_id,
            "Explain the architecture and step-by-step pipeline of this project.",
            "pipeline",
        )
        st.rerun()

st.divider()

# Render chat history
for msg in st.session_state.messages.get(selected_id, []):
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("intent"):
            st.caption(f"Intent: `{msg['intent']}`")
        st.markdown(msg["content"])
        sources = msg.get("sources") or []
        if sources:
            with st.expander(f"Cited sources ({len(sources)})"):
                for src in sources:
                    st.markdown(f"- `{src}`")

# Chat input
if prompt := st.chat_input("Ask about the repo or paste an error traceback..."):
    ask_repo(selected_id, prompt, mode)
    st.rerun()
