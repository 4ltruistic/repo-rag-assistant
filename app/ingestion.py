import json
import re
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_embeddings, get_settings

GITHUB_URL_PATTERN = re.compile(
    r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$"
)

IGNORE_DIRS = {
    ".git",
    ".github",
    ".vscode",
    ".idea",
    "node_modules",
    "venv",
    ".venv",
    "env",
    "__pycache__",
    "dist",
    "build",
    "target",
    ".next",
    ".pytest_cache",
    "coverage",
    "data",
}

ALLOWED_EXTENSIONS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".java",
    ".go",
    ".rs",
    ".c",
    ".cpp",
    ".h",
    ".cs",
    ".rb",
    ".php",
    ".md",
    ".txt",
    ".rst",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".sql",
    ".sh",
    ".html",
    ".css",
}

ALLOWED_FILENAMES = {
    "Dockerfile",
    "Makefile",
    "Procfile",
    "requirements.txt",
    ".env.example",
}

IGNORE_FILES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Cargo.lock",
}


def parse_github_url(url: str) -> tuple[str, str, str]:
    """Validate GitHub URL and return (clean_url, display_name, repo_id)."""
    match = GITHUB_URL_PATTERN.match(url.strip())
    if not match:
        raise ValueError(
            "Invalid GitHub URL. Use format: https://github.com/<owner>/<repo>"
        )
    owner, repo = match.group(1), match.group(2)
    clean_url = f"https://github.com/{owner}/{repo}"
    display_name = f"{owner}/{repo}"
    repo_id = re.sub(r"[^a-z0-9_-]+", "_", f"{owner}_{repo}".lower()).strip("_")
    return clean_url, display_name, repo_id


def get_vector_store() -> Chroma:
    """Open the persistent ChromaDB vector store for the active provider."""
    settings = get_settings()
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
    )


def load_registry() -> dict[str, dict]:
    path = get_settings().registry_path
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_registry(registry: dict[str, dict]) -> None:
    path = get_settings().registry_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def list_repos() -> list[dict]:
    registry = load_registry()
    return sorted(
        registry.values(),
        key=lambda r: r.get("ingested_at", ""),
        reverse=True,
    )


def load_repo_tree(repo_id: str) -> str:
    tree_path = get_settings().trees_dir / f"{repo_id}.txt"
    if tree_path.exists():
        return tree_path.read_text(encoding="utf-8")
    return "(file tree not available)"


def _should_read_file(path: Path, max_bytes: int) -> bool:
    if path.name in IGNORE_FILES:
        return False
    if path.name not in ALLOWED_FILENAMES and path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return False
    try:
        size = path.stat().st_size
    except OSError:
        return False
    return 0 < size <= max_bytes


def _priority_key(rel_path: str) -> tuple[int, str]:
    """Read README, configs, and entry points first before hitting max_files."""
    lower = rel_path.lower()
    if lower.startswith("readme"):
        return (0, rel_path)
    if lower in {
        "requirements.txt",
        "pyproject.toml",
        "package.json",
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
    }:
        return (1, rel_path)
    if lower.endswith(("main.py", "app.py", "index.js", "index.ts", "server.py")):
        return (2, rel_path)
    return (3, rel_path)


def _collect_documents(repo_root: Path, repo_id: str) -> tuple[list[Document], str]:
    settings = get_settings()
    candidates: list[tuple[str, Path]] = []

    for path in repo_root.rglob("*"):
        if any(part in IGNORE_DIRS for part in path.relative_to(repo_root).parts):
            continue
        if path.is_file() and _should_read_file(path, settings.max_file_bytes):
            rel_path = path.relative_to(repo_root).as_posix()
            candidates.append((rel_path, path))

    candidates.sort(key=lambda item: _priority_key(item[0]))
    selected = candidates[: settings.max_files]

    documents: list[Document] = []
    tree_lines: list[str] = []

    for rel_path, full_path in selected:
        try:
            text = full_path.read_text(encoding="utf-8", errors="ignore").strip()
        except OSError:
            continue
        if not text:
            continue
        tree_lines.append(rel_path)
        documents.append(
            Document(
                page_content=f"File: {rel_path}\n\n{text}",
                metadata={"repo_id": repo_id, "source": rel_path},
            )
        )

    tree_text = "\n".join(sorted(tree_lines))
    return documents, tree_text


def ingest_github_repo(repo_url: str) -> dict:
    """Shallow-clone a GitHub repo, chunk files, embed, and store in ChromaDB."""
    settings = get_settings()
    clean_url, display_name, repo_id = parse_github_url(repo_url)

    with tempfile.TemporaryDirectory() as tmpdir:
        target_dir = Path(tmpdir) / "repo"
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", clean_url, str(target_dir)],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Cloning timed out after 120 seconds.") from exc
        except subprocess.CalledProcessError as exc:
            err = (exc.stderr or exc.stdout or "").strip()
            raise RuntimeError(f"Failed to clone repository: {err}") from exc

        documents, tree_text = _collect_documents(target_dir, repo_id)

    if not documents:
        raise ValueError("No supported source or documentation files were found in this repo.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(documents)

    vector_store = get_vector_store()

    # Remove old chunks first so re-ingesting the same repo never creates duplicates
    try:
        vector_store.delete(where={"repo_id": repo_id})
    except Exception:
        pass

    # Add chunks in batches to stay well within embedding API limits
    batch_size = 16 if settings.provider in {"ollama_hf", "ollama"} else 100
    for i in range(0, len(chunks), batch_size):
        vector_store.add_documents(chunks[i : i + batch_size])

    tree_path = settings.trees_dir / f"{repo_id}.txt"
    tree_path.write_text(tree_text, encoding="utf-8")

    repo_info = {
        "repo_id": repo_id,
        "name": display_name,
        "url": clean_url,
        "file_count": len(documents),
        "chunk_count": len(chunks),
        "provider": settings.provider,
        "ingested_at": datetime.now(timezone.utc).isoformat(),
    }

    registry = load_registry()
    registry[repo_id] = repo_info
    save_registry(registry)

    return repo_info


def delete_repo(repo_id: str) -> bool:
    """Delete a repo's vectors, saved file tree, and registry entry."""
    registry = load_registry()
    if repo_id not in registry:
        return False

    vector_store = get_vector_store()
    try:
        vector_store.delete(where={"repo_id": repo_id})
    except Exception:
        pass

    tree_path = get_settings().trees_dir / f"{repo_id}.txt"
    if tree_path.exists():
        tree_path.unlink()

    del registry[repo_id]
    save_registry(registry)
    return True
