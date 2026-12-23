import asyncio
import importlib
import json
import sys
import types
import unittest
from unittest.mock import patch


class FakeBaseModel:
    def __init__(self, **values):
        self.__dict__.update(values)


class FakeFastAPI:
    def __init__(self, **kwargs):
        pass

    def add_middleware(self, *args, **kwargs):
        pass

    def get(self, *args, **kwargs):
        return lambda function: function

    def post(self, *args, **kwargs):
        return lambda function: function


class FakeEventSourceResponse:
    def __init__(self, body):
        self.body = body


class ApiStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fastapi = types.ModuleType("fastapi")
        fastapi.FastAPI = FakeFastAPI
        fastapi.HTTPException = type("HTTPException", (Exception,), {})
        fastapi.Query = lambda value, **kwargs: value
        fastapi.Response = type("Response", (), {})

        middleware = types.ModuleType("fastapi.middleware")
        cors = types.ModuleType("fastapi.middleware.cors")
        cors.CORSMiddleware = type("CORSMiddleware", (), {})
        pydantic = types.ModuleType("pydantic")
        pydantic.BaseModel = FakeBaseModel
        pydantic.Field = lambda *args, **kwargs: None
        sse = types.ModuleType("sse_starlette")
        sse_module = types.ModuleType("sse_starlette.sse")
        sse_module.EventSourceResponse = FakeEventSourceResponse

        store = types.ModuleType("src.store")
        store.DocaVectorStore = type("DocaVectorStore", (), {})
        store.CHROMA_DIR = None
        generator = types.ModuleType("src.generator")
        generator.DocaGenerator = type("DocaGenerator", (), {})
        generator.SYSTEM_PROMPT = "system"
        generator.load_config = lambda: {}
        offline = types.ModuleType("src.offline_guard")
        offline.check_offline_status = lambda **kwargs: {}
        readiness = types.ModuleType("src.readiness")
        readiness.build_readiness_report = lambda **kwargs: {}
        readiness.check_ollama_model = lambda *args: {}
        readiness.count_scoped_chunks = lambda *args: 0

        requests = types.ModuleType("requests")
        request_exception = type("RequestException", (Exception,), {})
        requests.exceptions = types.SimpleNamespace(
            RequestException=request_exception,
            ConnectionError=type("ConnectionError", (request_exception,), {}),
            Timeout=type("Timeout", (request_exception,), {}),
        )

        modules = {
            "fastapi": fastapi,
            "fastapi.middleware": middleware,
            "fastapi.middleware.cors": cors,
            "pydantic": pydantic,
            "sse_starlette": sse,
            "sse_starlette.sse": sse_module,
            "src.store": store,
            "src.generator": generator,
            "src.offline_guard": offline,
            "src.readiness": readiness,
            "requests": requests,
        }
        cls.module_patch = patch.dict(sys.modules, modules)
        cls.module_patch.start()
        cls.api = importlib.import_module("backend.api")
        cls.requests = requests

    @classmethod
    def tearDownClass(cls):
        sys.modules.pop("backend.api", None)
        cls.module_patch.stop()

    def test_greeting_sse_bypasses_readiness_and_has_no_citations(self):
        self.api.get_health = lambda: self.fail("Fast reply must bypass readiness checks")
        request = types.SimpleNamespace(question="hello", stream=True)

        response = asyncio.run(self.api.query_endpoint(request))

        async def collect():
            return [json.loads(item["data"]) async for item in response.body]

        events = asyncio.run(collect())
        self.assertEqual(events[0]["event"], "meta")
        self.assertEqual(events[0]["citations"], [])
        self.assertIn("Hello!", events[1]["token"])
        self.assertEqual(events[2]["event"], "done")
        self.assertTrue(events[2]["conversation"])
        self.assertNotIn("total_time_s", events[2])

    def test_capability_reply_bypasses_readiness_without_metrics_or_citations(self):
        self.api.get_health = lambda: self.fail("Fast reply must bypass readiness checks")
        request = types.SimpleNamespace(question="what u can answer", stream=True)

        response = asyncio.run(self.api.query_endpoint(request))

        async def collect():
            return [json.loads(item["data"]) async for item in response.body]

        events = asyncio.run(collect())
        self.assertEqual(events[0]["citations"], [])
        self.assertIn("exam schedules", events[1]["token"])
        self.assertTrue(events[2]["conversation"])
        self.assertNotIn("total_time_s", events[2])

    def test_exact_french_student_notices_query_cites_only_matching_title(self):
        matching = {
            "text": "Veuillez activer votre compte extranet.",
            "document_name": "{069B-example}.pdf",
            "page_number": 2,
            "article_id": "Avis aux étudiants - Activation du compte extranet",
            "institution": "Université tunisienne",
            "country": "Tunisie",
            "ocr": False,
            "ocr_confidence": None,
        }
        unrelated_notice = {
            **matching,
            "page_number": 3,
            "article_id": "Avis relatif aux marchés publics",
            "text": "Appel d'offres et marchés publics.",
        }

        class Store:
            def retrieve(self, *args, **kwargs):
                return {
                    "results": [matching, dict(matching), unrelated_notice],
                    "max_similarity": 0.8,
                    "is_answerable": True,
                }

        class Generator:
            country = "Tunisie"
            base_url = "http://127.0.0.1:11434"
            model = "qwen2.5:7b-instruct"
            temperature = 0.0

            @staticmethod
            def _detect_query_language(question):
                return "fra"

            @staticmethod
            def _format_context_and_citations(chunks, lang):
                citations = [
                    {"document_name": chunk["document_name"], "page_number": chunk["page_number"]}
                    for chunk in chunks
                ]
                return "grounded context", citations, []

        class OllamaResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                pass

            def iter_lines(self):
                return [b'{"done": true}']

        self.api.app_state = {"store": Store(), "generator": Generator()}
        self.api.requests.post = lambda *args, **kwargs: OllamaResponse()

        async def collect():
            return [json.loads(item) async for item in self.api.sse_query_generator("qui sont les avis aux étudiants")]

        events = asyncio.run(collect())
        self.assertEqual(len(events[0]["citations"]), 1)
        self.assertEqual(events[0]["citations"][0]["document_name"], "{069B-example}.pdf")
        self.assertEqual(events[0]["citations"][0]["page_number"], 2)

    def test_weak_retrieval_refuses_without_citations_or_model_call(self):
        class Store:
            def retrieve(self, *args, **kwargs):
                return {
                    "results": [{"text": "Doctorate admission procedure.", "document_name": "admission.pdf"}],
                    "max_similarity": 0.8,
                    "is_answerable": True,
                }

        class Generator:
            country = "Tunisie"

            @staticmethod
            def _detect_query_language(question):
                return "eng"

        self.api.app_state = {"store": Store(), "generator": Generator()}
        self.api.requests.post = lambda *args, **kwargs: self.fail("Weak retrieval must not call Ollama")

        async def collect():
            return [json.loads(item) async for item in self.api.sse_query_generator("Where are January exams?")]

        events = asyncio.run(collect())
        self.assertEqual(events[0]["source_status"], "no_relevant_source")
        self.assertEqual(events[0]["citations"], [])
        self.assertTrue(events[-1]["refused"])
        self.assertIsNone(events[-1]["office"])

    def test_ollama_connection_error_emits_classified_error_after_citations(self):
        chunk = {
            "text": "Calendrier des examens du premier semestre.",
            "document_name": "calendar.pdf",
            "page_number": 1,
            "article_id": "Calendar",
            "institution": "Université tunisienne",
            "country": "Tunisie",
            "ocr": False,
            "ocr_confidence": None,
        }

        class Store:
            def retrieve(self, *args, **kwargs):
                return {"results": [chunk], "max_similarity": 0.8, "is_answerable": True}

        class Generator:
            country = "Tunisie"
            base_url = "http://127.0.0.1:11434"
            model = "qwen2.5:7b-instruct"
            temperature = 0.0

            @staticmethod
            def _detect_query_language(question):
                return "eng"

            @staticmethod
            def _format_context_and_citations(chunks, lang):
                return "calendar context", [{"document_name": "calendar.pdf"}], []

        self.api.app_state = {"store": Store(), "generator": Generator()}

        def fail_connection(*args, **kwargs):
            raise self.requests.exceptions.ConnectionError("private socket detail")

        self.api.requests.post = fail_connection

        async def collect():
            return [json.loads(item) async for item in self.api.sse_query_generator("When are the exams?")]

        events = asyncio.run(collect())
        self.assertEqual(events[0]["event"], "meta")
        self.assertTrue(events[0]["citations"])
        self.assertEqual(events[-2]["event"], "meta")
        self.assertEqual(events[-2]["citations"], [])
        self.assertEqual(events[-1]["event"], "error")
        self.assertEqual(events[-1]["code"], "ollama_unavailable")
        self.assertNotIn("private socket detail", events[-1]["error"])

    def test_ocr_uncertainty_stops_generation_and_keeps_citation_for_verification(self):
        chunk = {
            "text": "Calendrier examens\nJune 7 2027\nJune 7 2027\nJune 7 2027",
            "document_name": "calendar.pdf",
            "page_number": 1,
            "article_id": "Calendar",
            "institution": "Université tunisienne",
            "country": "Tunisie",
            "ocr": True,
            "ocr_confidence": 77,
        }
        duplicate_chunk = dict(chunk)
        other_page_chunk = {**chunk, "page_number": 2}

        class Store:
            def retrieve(self, *args, **kwargs):
                return {"results": [chunk, duplicate_chunk, other_page_chunk], "max_similarity": 0.8, "is_answerable": True}

        class Generator:
            country = "Tunisie"

            @staticmethod
            def _detect_query_language(question):
                return "eng"

            @staticmethod
            def _format_context_and_citations(chunks, lang):
                citations = [
                    {
                        "citation_index": index,
                        "document_name": item["document_name"],
                        "page_number": item["page_number"],
                        "article_id": item["article_id"],
                        "institution": item["institution"],
                        "country": item["country"],
                        "ocr": item["ocr"],
                        "ocr_confidence": item["ocr_confidence"],
                        "ocr_warning": "OCR text, verify in the original",
                    }
                    for index, item in enumerate(chunks, 1)
                ]
                return "", citations, []

        self.api.app_state = {"store": Store(), "generator": Generator()}
        self.api.requests.post = lambda *args, **kwargs: self.fail("Uncertain OCR must not call Ollama")

        async def collect():
            return [json.loads(item) async for item in self.api.sse_query_generator("When are exams?")]

        events = asyncio.run(collect())
        self.assertEqual(events[0]["source_status"], "uncertain_ocr")
        self.assertEqual(events[0]["citations"][0]["document_name"], "calendar.pdf")
        self.assertEqual(events[0]["citations"][0]["page_number"], 1)
        self.assertEqual([citation["page_number"] for citation in events[0]["citations"]], [1, 2])
        self.assertTrue(any("No exact dates are confirmed" in warning for warning in events[0]["warnings"]))
        self.assertTrue(events[-1]["refused"])
        self.assertTrue(events[-1]["uncertain"])
        self.assertIn("can't confirm the date", events[1]["token"])


if __name__ == "__main__":
    unittest.main()
