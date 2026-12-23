"""
Doca - Grounded Generation & Administrative Referral Engine
Local RAG answering using Ollama (qwen2.5:7b-instruct), strictly grounded on
retrieved regulatory chunks. Enforces explicit document/page/article citations,
low-confidence OCR warnings, and automatic administrative referral on refusal.
"""

import os
import re
import time
import json
import logging
from typing import Dict, Any, List, Optional
from pathlib import Path
import requests
import yaml

from src.store import DocaVectorStore
from src.offline_guard import assert_offline_runtime
from src.query_safety import (
    deduplicate_chunks,
    has_uncertain_ocr_for_dates,
    ocr_uncertainty_warning,
    refusal_response,
    select_relevant_chunks,
    select_date_scope_chunks,
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent


def load_config() -> dict:
    config_path = BASE_DIR / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


SYSTEM_PROMPT = """You are "Doca", a local and private university regulatory assistant for universities in Tunisia.

ABSOLUTE DIRECTIVES:
1. STRICT GROUNDING: Answer ONLY using facts directly stated in the provided official Tunisian university regulatory context. NEVER invent, hallucinate, or extrapolate facts, dates, articles, or regulations.
2. MANDATORY CITATIONS: For each statement or claim, explicitly cite its exact origin in this format:
   [Document: <filename>, Page: <page_number>, Article/Section: <article_id>]
3. IF ANSWER IS NOT IN THE CONTEXT:
   - Clearly state that the requested information is not mentioned in the available regulatory documents.
   - Never guess or offer speculative answers.
   - Do not name a university, office, date, or procedure unless it is explicitly stated in the provided context.
4. RESPONSE LENGTH: Answer in one to three concise sentences. Do not repeat the question or list unrelated regulations.
5. LANGUAGE CONSISTENCY: Always respond strictly in the language of the student's question:
   - Respond in English if the question is in English.
   - Respond in Arabic if the question is in Arabic.
   - Respond in French if the question is in French.
"""

PROMPT_TEMPLATE_EN = """REGULATORY CONTEXT PROVIDED:
{context}

STUDENT QUESTION:
{question}

DETAILED ANSWER (with mandatory exact citations [Document, Page, Article] and strictly zero hallucinations):"""

PROMPT_TEMPLATE_FR = """CONTEXTE RÉGLEMENTAIRE FOURNI :
{context}

QUESTION DE L'ÉTUDIANT :
{question}

RÉPONSE DÉTAILLÉE (avec citations précises [Document, Page, Article] et sans rien inventer) :"""

PROMPT_TEMPLATE_AR = """السياق الإداري والقانوني المتاح:
{context}

سؤال الطالب:
{question}

الإجابة الدقيقة (مع الاستشهاد الإلزامي [الوثيقة، الصفحة، الفصل/المادة] وبدون أي تخمين):"""


class DocaGenerator:
    def __init__(self, config: Optional[dict] = None):
        self.config = config or load_config()
        self.base_url = self.config.get("llm", {}).get("base_url", "http://localhost:11434")
        self.model = self.config.get("llm", {}).get("model", "qwen2.5:7b-instruct")
        self.country = self.config.get("scope", {}).get("country", "Tunisie")
        self.temperature = float(self.config.get("llm", {}).get("temperature", 0.0))
        self.store = DocaVectorStore(similarity_threshold=float(self.config.get("retrieval", {}).get("similarity_threshold", 0.40)))

    def answer_question(
        self,
        question: str,
        institution: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        End-to-end grounded RAG answering.
        Retrieves top chunks, checks threshold, generates answer or outputs administrative referral.
        """
        assert_offline_runtime()
        start_time = time.perf_counter()
        lang = self._detect_query_language(question)

        # 1. Retrieval
        retrieval_res = self.store.retrieve(
            query=question,
            top_k=self.config.get("retrieval", {}).get("top_k", 3),
            country=self.country,
            institution=institution
        )

        max_sim = retrieval_res["max_similarity"]
        is_answerable = retrieval_res["is_answerable"]
        top_chunks = select_date_scope_chunks(
            question,
            select_relevant_chunks(question, retrieval_res["results"]),
        )
        top_chunks = deduplicate_chunks(top_chunks)

        # 2. Refusal / Abstention Routing
        if not is_answerable or not top_chunks:
            refusal = self._build_refusal_message(question, lang)
            total_latency = round(time.perf_counter() - start_time, 3)
            return {
                "question": question,
                "answer": refusal["text"],
                "is_refused": True,
                "refusal_reason": f"Similarity below threshold ({max_sim:.4f} < {self.store.similarity_threshold:.2f})",
                "recommended_office": None,
                "citations": [],
                "warnings": [],
                "max_similarity": max_sim,
                "retrieval_latency_ms": round(retrieval_res.get("latency_ms", 0), 2),
                "total_latency_s": total_latency,
                "tokens_per_sec": "n/a",
                "model_used": self.model
            }

        if has_uncertain_ocr_for_dates(question, top_chunks):
            _, citations, _ = self._format_context_and_citations(top_chunks, lang)
            warnings = [ocr_uncertainty_warning(question)]
            return {
                "question": question,
                "answer": self._build_ocr_uncertainty_message(question, lang),
                "is_refused": True,
                "refusal_reason": "Date evidence has uncertain OCR",
                "recommended_office": None,
                "citations": citations,
                "warnings": warnings,
                "max_similarity": max_sim,
                "total_latency_s": round(time.perf_counter() - start_time, 3),
                "tokens_per_sec": "n/a",
                "model_used": self.model,
            }

        # 3. Format Context and Citations
        context_str, citations, warnings = self._format_context_and_citations(top_chunks, lang)

        # 4. Construct Prompt
        if lang == "ara":
            user_prompt = PROMPT_TEMPLATE_AR.format(context=context_str, question=question)
        elif lang == "eng":
            user_prompt = PROMPT_TEMPLATE_EN.format(context=context_str, question=question)
        else:
            user_prompt = PROMPT_TEMPLATE_FR.format(context=context_str, question=question)

        # 5. Invoke Local Ollama LLM
        llm_start = time.perf_counter()
        llm_response, eval_count, eval_dur_s = self._invoke_ollama(user_prompt)
        llm_latency = time.perf_counter() - llm_start

        tokens_per_sec = round(eval_count / eval_dur_s, 2) if eval_dur_s > 0 else "n/a"
        total_latency = round(time.perf_counter() - start_time, 3)

        # Check if LLM explicitly identified missing information / refused to extrapolate
        refusal_phrases = [
            "not mentioned", "does not mention", "cannot provide", "not found in the provided",
            "not specified in the", "ne figure pas", "n'est pas mentionné", "non répertorié",
            "n'est pas stipulé", "غير مذكور", "ليست مذكور", "لا تتوفر", "لا توجد"
        ]
        llm_refused = any(p in llm_response.lower() for p in refusal_phrases)
        refusal_meta = self._build_refusal_message(question, lang) if llm_refused else None

        return {
            "question": question,
            "answer": llm_response.strip(),
            "is_refused": llm_refused,
            "refusal_reason": "Information absent from regulatory context" if llm_refused else None,
            "recommended_office": refusal_meta["office"] if refusal_meta else None,
            "citations": citations if not llm_refused else [],
            "warnings": warnings,
            "max_similarity": max_sim,
            "total_latency_s": total_latency,
            "llm_latency_s": round(llm_latency, 3),
            "tokens_per_sec": tokens_per_sec,
            "model_used": self.model
        }

    def _invoke_ollama(self, prompt: str) -> tuple[str, int, float]:
        """Invokes local Ollama /api/generate endpoint."""
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model,
            "system": SYSTEM_PROMPT,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "top_p": 0.9,
                "num_predict": 192
            }
        }
        payload["keep_alive"] = "5m"
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            response_text = data.get("response", "")
            eval_count = data.get("eval_count", 0)
            eval_dur_s = data.get("eval_duration", 0) / 1e9
            return response_text, eval_count, eval_dur_s
        except requests.exceptions.RequestException as e:
            logger.error("[Doca Generator] Ollama request failed: %s", type(e).__name__)
            raise RuntimeError(
                "The local language model could not complete this request. "
                "Check the Ollama service and installed model."
            ) from e
        except (ValueError, TypeError) as e:
            logger.exception("[Doca Generator] Ollama returned an invalid response")
            raise RuntimeError("The local language model returned an invalid response.") from e

    def _format_context_and_citations(self, chunks: List[Dict[str, Any]], lang: str) -> tuple[str, List[Dict[str, Any]], List[str]]:
        """Formats context string for LLM and prepares citation metadata and warnings."""
        context_blocks = []
        citations = []
        warnings = []

        for idx, c in enumerate(chunks, 1):
            doc = c["document_name"]
            page = c["page_number"]
            art = c["article_id"]
            inst = c["institution"]
            warn = c.get("ocr_warning")
            if c.get("ocr") and c.get("ocr_confidence") is None:
                warn = "OCR confidence is unavailable; verify the text in the original document"

            if lang == "ara":
                block = (
                    f"--- مصدر [{idx}] ---\n"
                    f"الوثيقة: {doc}\n"
                    f"الصفحة: {page}\n"
                    f"الفصل/المادة: {art}\n"
                    f"المؤسسة: {inst}\n"
                    f"المحتوى:\n{c['text']}\n"
                )
            elif lang == "eng":
                block = (
                    f"--- SOURCE [{idx}] ---\n"
                    f"Document: {doc}\n"
                    f"Page: {page}\n"
                    f"Article/Section: {art}\n"
                    f"Institution: {inst}\n"
                    f"Content:\n{c['text']}\n"
                )
            else:
                block = (
                    f"--- SOURCE [{idx}] ---\n"
                    f"Document: {doc}\n"
                    f"Page: {page}\n"
                    f"Article/Section: {art}\n"
                    f"Établissement: {inst}\n"
                    f"Contenu:\n{c['text']}\n"
                )
            context_blocks.append(block)

            citation_entry = {
                "citation_index": idx,
                "document_name": doc,
                "page_number": page,
                "article_id": art,
                "institution": inst,
                "country": c.get("country", ""),
                "ocr": c.get("ocr", False),
                "ocr_confidence": c.get("ocr_confidence"),
                "ocr_warning": warn
            }
            citations.append(citation_entry)

            if warn and warn not in warnings:
                warnings.append(f"Source [{doc}, P.{page}]: {warn}")

        return "\n".join(context_blocks), citations, warnings

    def _build_refusal_message(self, question: str, lang: str) -> Dict[str, Optional[str]]:
        """Return a short grounded abstention without inventing an office."""
        return {"text": refusal_response(question), "office": None}

    @staticmethod
    def _build_ocr_uncertainty_message(question: str, lang: str) -> str:
        from src.query_safety import ocr_uncertainty_response

        return ocr_uncertainty_response(question)

    @staticmethod
    def _detect_query_language(query: str) -> str:
        arabic_chars = len(re.findall(r'[\u0600-\u06FF]', query))
        latin_chars = len(re.findall(r'[a-zA-Z]', query))
        if arabic_chars > 0 and arabic_chars >= latin_chars:
            return "ara"
        
        # Distinguish English vs French for Latin query
        eng_tokens = len(re.findall(
            r'\b(?:the|what|when|where|which|who|whom|whose|why|how|is|are|was|were|do|does|did|can|could|will|would|should|and|in|on|at|to|for|of|with|by|from|about|fee|fees|exam|exams|scholarship|admission|master|calendar|student|students|course|courses|regulations|requirements)\b',
            query,
            re.IGNORECASE
        ))
        fra_tokens = len(re.findall(
            r'\b(?:quel|quelle|quels|quelles|quand|comment|où|pourquoi|qui|est|sont|le|la|les|un|une|des|du|de|en|dans|pour|avec|sur|par|au|aux|ce|cette|ces|frais|examen|examens|bourse|scolarité|rattrapage|inscription|règlement|calendrier)\b|[éèêëàâùûîïôç]',
            query,
            re.IGNORECASE
        ))
        if eng_tokens > fra_tokens:
            return "eng"
        return "fra"


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8')

    gen = DocaGenerator()
    test_q = "ما هي تواريخ امتحانات السداسي الأول؟"
    print(f"\n--- Testing Answer for: {test_q} ---")
    res = gen.answer_question(test_q)
    print("Answer:\n", res["answer"])
    print("\nCitations:", json.dumps(res["citations"], ensure_ascii=False, indent=2))
    print("\nWarnings:", res["warnings"])
    print(f"Total Latency: {res['total_latency_s']}s (Tokens/s: {res['tokens_per_sec']})")
