"""Local model and corpus readiness checks shared by Doca interfaces."""

import json
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen


def count_scoped_chunks(collection: Any, country: str) -> int:
    """Count chunks by metadata using Chroma's filtered get API."""
    result = collection.get(where={"country": country}, include=[])
    return len(result["ids"])


def check_ollama_model(base_url: str, model_name: str) -> dict[str, Any]:
    """Check that the configured Ollama model is installed on a loopback service."""
    host = urlsplit(base_url).hostname
    if host not in {"127.0.0.1", "localhost", "::1"}:
        return {
            "reachable": False,
            "model_available": False,
            "message": "Doca only connects to an Ollama service on this computer.",
        }

    try:
        with urlopen(f"{base_url.rstrip('/')}/api/tags", timeout=1.5) as response:
            payload = json.load(response)
    except (OSError, TimeoutError, URLError, ValueError) as exc:
        return {
            "reachable": False,
            "model_available": False,
            "message": f"Local Ollama is unavailable: {exc}",
        }

    installed_models = {
        item.get("name") or item.get("model")
        for item in payload.get("models", [])
        if isinstance(item, dict)
    }
    return {
        "reachable": True,
        "model_available": model_name in installed_models,
        "message": None,
    }


def build_readiness_report(
    *,
    ollama: dict[str, Any],
    model_name: str,
    embedding_model_name: str,
    embedding_error: str | None,
    source_pdf_count: int,
    vector_index_exists: bool,
    indexed_chunks: int,
    docs_directory: Path,
) -> dict[str, Any]:
    """Describe every local prerequisite without treating an empty corpus as ready."""
    issues = []
    if not ollama["reachable"]:
        issues.append(
            "Local Ollama is not reachable at 127.0.0.1:11434. Start Ollama, then refresh this status."
        )
    elif not ollama["model_available"]:
        issues.append(
            f"The Ollama model '{model_name}' is not installed. Install it explicitly with "
            f"`ollama pull {model_name}`."
        )

    if embedding_error:
        issues.append(
            f"The local embedding model '{embedding_model_name}' could not be loaded. "
            "Prepare its cache as documented in README.md; Doca does not download it at runtime."
        )

    if source_pdf_count == 0:
        issues.append(
            f"No source PDFs were found in `{docs_directory}`. Add verified, current official "
            "Tunisian university regulations there before indexing."
        )

    if not vector_index_exists or indexed_chunks == 0:
        issues.append(
            "The local regulation index is missing or empty. After adding PDFs, run "
            "`python -m src.ingest` and then `python -m src.store` from the repository root."
        )

    return {
        "ready": not issues,
        "status": "ready" if not issues else "degraded",
        "ollama_available": ollama["reachable"],
        "ollama_model_available": ollama["model_available"],
        "ollama_message": ollama.get("message"),
        "embedding_model_available": not bool(embedding_error),
        "embedding_model_error": embedding_error,
        "source_pdf_count": source_pdf_count,
        "vector_index_exists": vector_index_exists,
        "vector_store_documents": indexed_chunks,
        "issues": issues,
    }
