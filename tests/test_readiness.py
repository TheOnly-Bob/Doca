import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from src.readiness import build_readiness_report, check_ollama_model


class ReadinessTests(unittest.TestCase):
    def test_ollama_must_have_the_configured_model(self):
        response = io.BytesIO(json.dumps({"models": [{"name": "qwen2.5:3b-instruct"}]}).encode())
        with patch("src.readiness.urlopen", return_value=response):
            status = check_ollama_model("http://127.0.0.1:11434", "qwen2.5:7b-instruct")

        self.assertTrue(status["reachable"])
        self.assertFalse(status["model_available"])

    def test_ollama_check_refuses_non_loopback_hosts(self):
        with patch("src.readiness.urlopen") as open_url:
            status = check_ollama_model("https://example.com", "qwen2.5:7b-instruct")

        self.assertFalse(status["reachable"])
        open_url.assert_not_called()

    def test_empty_source_and_index_are_reported_as_not_ready(self):
        report = build_readiness_report(
            ollama={"reachable": True, "model_available": True, "message": None},
            model_name="qwen2.5:7b-instruct",
            embedding_model_name="multilingual-embeddings",
            embedding_error=None,
            source_pdf_count=0,
            vector_index_exists=False,
            indexed_chunks=0,
            docs_directory=Path("data/docs"),
        )

        self.assertFalse(report["ready"])
        self.assertEqual(report["status"], "degraded")
        self.assertTrue(any("No source PDFs" in issue for issue in report["issues"]))
        self.assertTrue(any("python -m src.ingest" in issue for issue in report["issues"]))

    def test_ready_requires_models_and_a_nonempty_local_corpus(self):
        report = build_readiness_report(
            ollama={"reachable": True, "model_available": True, "message": None},
            model_name="qwen2.5:7b-instruct",
            embedding_model_name="multilingual-embeddings",
            embedding_error=None,
            source_pdf_count=2,
            vector_index_exists=True,
            indexed_chunks=14,
            docs_directory=Path("data/docs"),
        )

        self.assertTrue(report["ready"])
        self.assertEqual(report["issues"], [])


if __name__ == "__main__":
    unittest.main()
