"""Deterministic conversational and evidence-safety helpers for Doca queries."""

import re
import unicodedata
from typing import Any


_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u0600-\u06ff]+", re.IGNORECASE)
_STOPWORDS = {
    "eng": {
        "a", "an", "and", "are", "can", "could", "do", "does", "for", "how",
        "i", "in", "is", "it", "me", "of", "on", "please", "the", "this",
        "to", "was", "what", "when", "where", "which", "who", "with", "you",
        "your", "came",
    },
    "fra": {
        "au", "aux", "avec", "ce", "cette", "dans", "de", "des", "du", "en",
        "est", "et", "la", "le", "les", "ma", "moi", "mon", "ou", "par", "pour",
        "que", "qui", "quoi", "sur", "un", "une", "vous", "votre",
    },
    "ara": {
        "ما", "متى", "هل", "من", "في", "عن", "على", "الى", "إلى", "هو", "هي",
        "أنا", "انا", "مع", "هذا", "هذه", "و", "يا",
    },
}
_SYNONYMS = (
    {"exam", "exams", "examen", "examens", "examination", "examinations", "اختبار", "امتحان", "امتحانات"},
    {"holiday", "holidays", "vacation", "vacations", "vacance", "vacances", "conge", "conges", "عطلة", "عطل", "عيد", "أعياد"},
    {"date", "dates", "calendar", "calendrier", "schedule", "وقت", "تاريخ", "تواريخ", "روزنامة"},
    {"student", "students", "etudiant", "etudiants", "étudiant", "étudiants", "طالب", "طلبة", "طلاب"},
    {"registration", "enrolment", "enrollment", "inscription", "inscriptions", "تسجيل"},
    {"admission", "admissions", "candidature", "candidatures", "قبول", "ترشح"},
    {"master", "masters", "mastère", "mastere", "ماجستير", "ماستر"},
    {"fee", "fees", "tuition", "frais", "معاليم", "رسوم"},
    {"notice", "notices", "avis", "annonce", "annonces", "بلاغ", "إعلان"},
)
_HOLIDAY_TERMS = {"holiday", "holidays", "vacation", "vacations", "vacance", "vacances", "conge", "conges", "عطلة", "عطل"}
_DATE_TERMS = {
    "when", "date", "dates", "calendar", "calendrier", "schedule", "quand", "date", "dates",
    "متى", "تاريخ", "تواريخ", "روزنامة", "exam", "exams", "examen", "examens", "امتحان", "امتحانات",
}
_MONTH_GROUPS = (
    {"january", "janvier", "jan", "جانفي", "يناير"},
    {"february", "fevrier", "feb", "فيفري", "فبراير"},
    {"march", "mars", "مارس"},
    {"april", "avril", "أفريل", "ابريل"},
    {"may", "mai", "ماي"},
    {"june", "juin", "جوان", "يونيو"},
    {"july", "juillet", "جويلية", "يوليو"},
    {"august", "aout", "août", "أوت", "اغسطس"},
    {"september", "septembre", "سبتمبر"},
    {"october", "octobre", "أكتوبر", "اكتوبر"},
    {"november", "novembre", "نوفمبر"},
    {"december", "decembre", "ديسمبر"},
)


def normalize_query(text: str) -> str:
    """Normalize accents, punctuation, and whitespace for narrow intent matching."""
    normalized = unicodedata.normalize("NFKD", text.casefold())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    return " ".join(_TOKEN_RE.findall(normalized))


def detect_language(text: str) -> str:
    """Identify Arabic, English, or French for short deterministic replies."""
    if re.search(r"[\u0600-\u06ff]", text):
        return "ara"
    normalized = normalize_query(text)
    if re.search(
        r"\b(?:hi|hello|hey|good|morning|afternoon|evening|can|could|speak|talk|english|when|what|where|why|how|holiday|student|exams)\b",
        normalized,
    ):
        return "eng"
    return "fra"


def fast_response(question: str) -> dict[str, str] | None:
    """Answer only exact greetings and simple language capability questions."""
    normalized = normalize_query(question)
    if not normalized:
        return None

    language = detect_language(question)
    greetings = {
        "hi", "hello", "hey", "good morning", "good afternoon", "good evening",
        "bonjour", "bonjours", "bonsoir", "salut", "coucou",
        "مرحبا", "اهلا", "السلام عليكم", "سلام",
    }
    if normalized in greetings:
        greeting = {
            "eng": "Hello! You can ask me about Tunisian university regulations in English, French, or Arabic.",
            "fra": "Bonjour ! Vous pouvez me poser une question sur les réglementations universitaires tunisiennes, en français, anglais ou arabe.",
            "ara": "مرحباً! يمكنك سؤالي عن الأنظمة الجامعية التونسية بالعربية أو الفرنسية أو الإنجليزية.",
        }[language]
        return {"intent": "greeting", "language": language, "answer": greeting}

    language_terms = {
        "English": {"english", "anglais", "انجلي"},
        "French": {"french", "francais", "فرنسي"},
        "Arabic": {"arabic", "arabe", "عربي"},
    }
    tokens = set(normalized.split())
    requested_language = next(
        (
            name for name, terms in language_terms.items()
            if any(term in token for term in terms for token in tokens)
        ),
        None,
    )
    asks_to_speak = (
        re.search(r"\b(?:speak|talk|chat)\b", normalized)
        or re.search(r"\bparl\w*\b", normalized)
        or any(term in tokens for term in {
            "اتحدث", "احكي", "نتكلم", "تحكي", "التحدث", "اتكلم", "نتحدث", "تكلم",
        })
    )
    asks_about_language = (
        re.search(r"\b(?:do you speak|can i speak|can i talk|could i speak|i want to speak)\b", normalized)
        or re.search(r"\b(?:est ce que|puis je|peux je|je peux)\b", normalized)
        or any(term in tokens for term in {"هل", "يمكنني", "استطيع", "أستطيع"})
    )
    if requested_language and asks_to_speak and asks_about_language:
        translated_language = {
            "fra": {"English": "anglais", "French": "français", "Arabic": "arabe"},
            "ara": {"English": "الإنجليزية", "French": "الفرنسية", "Arabic": "العربية"},
        }
        display_language = translated_language.get(language, {}).get(requested_language, requested_language)
        answer = {
            "eng": f"Yes, I can continue in {display_language}. Ask your question about Tunisian university regulations.",
            "fra": f"Oui, je peux continuer en {display_language}. Posez votre question sur les réglementations universitaires tunisiennes.",
            "ara": f"نعم، يمكنني المتابعة باللغة {display_language}. اسألني عن الأنظمة الجامعية التونسية.",
        }[language]
        return {"intent": "language", "language": language, "answer": answer}

    return None


def needs_scope_clarification(question: str) -> bool:
    """Ask for missing holiday context rather than guessing which calendar applies."""
    terms = set(normalize_query(question).split())
    return bool(terms.intersection(_HOLIDAY_TERMS))


def immediate_response(question: str) -> dict[str, str] | None:
    """Return a no-model response for conversation or underspecified holiday requests."""
    response = fast_response(question)
    if response:
        return response
    if needs_scope_clarification(question):
        language = detect_language(question)
        answer = {
            "eng": "Which holiday and academic year do you mean? Doca can only confirm dates from official university documents indexed locally.",
            "fra": "De quelles vacances et de quelle année universitaire parlez-vous ? Doca ne peut confirmer que les dates présentes dans les documents officiels indexés localement.",
            "ara": "ما هي العطلة والسنة الجامعية المقصودتان؟ لا يمكن لدوكا تأكيد التواريخ إلا من الوثائق الجامعية الرسمية المفهرسة محلياً.",
        }[language]
        return {"intent": "clarification", "language": language, "answer": answer}
    return None


def refusal_response(question: str) -> str:
    language = detect_language(question)
    return {
        "eng": "I couldn't find a sufficiently relevant official source in the documents available locally. Please provide the university or consult its administration.",
        "fra": "Je n’ai pas trouvé de source officielle suffisamment pertinente dans les documents disponibles localement. Précisez l’université ou vérifiez auprès de son administration.",
        "ara": "لم أجد في الوثائق المتاحة محلياً مصدراً رسمياً ذا صلة كافية. يرجى تحديد الجامعة أو التثبت لدى إدارتها.",
    }[language]


def ocr_uncertainty_response(question: str) -> str:
    language = detect_language(question)
    return {
        "eng": "The relevant scanned text is unclear or has no reliable OCR confidence. I can't confirm the date; please check the original official document.",
        "fra": "Le texte numérisé pertinent est difficile à lire ou sa confiance OCR n’est pas fiable. Je ne peux pas confirmer la date ; veuillez vérifier le document officiel original.",
        "ara": "النص الممسوح ضوئياً ذو الصلة غير واضح أو لا تتوفر له درجة موثوقية OCR كافية. لا أستطيع تأكيد التاريخ؛ يرجى مراجعة الوثيقة الرسمية الأصلية.",
    }[language]


def _query_terms(text: str) -> set[str]:
    language = detect_language(text)
    stopwords = set().union(*_STOPWORDS.values())
    terms = {
        token for token in normalize_query(text).split()
        if len(token) > 2 and token not in stopwords and not token.isdigit()
    }
    if language == "fra":
        terms = {term[:-1] if term.endswith("s") and len(term) > 4 else term for term in terms}
    return terms


def _expand_terms(terms: set[str]) -> set[str]:
    expanded = set(terms)
    for group in _SYNONYMS:
        normalized_group = {normalize_query(term) for term in group}
        if terms.intersection(normalized_group):
            expanded.update(normalized_group)
    return expanded


def select_relevant_chunks(question: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only retrieved passages sharing a meaningful query concept."""
    query_terms = _expand_terms(_query_terms(question))
    if not query_terms:
        return []
    return [
        chunk for chunk in chunks
        if query_terms.intersection(_expand_terms(_query_terms(chunk.get("text", ""))))
    ]


def select_date_scope_chunks(question: str, chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Require an explicitly requested month/year to appear in the cited passage."""
    if not is_date_question(question):
        return chunks
    query_terms = set(normalize_query(question).split())
    requested_month = next(
        (month for month in _MONTH_GROUPS if query_terms.intersection({normalize_query(term) for term in month})),
        None,
    )
    requested_years = {term for term in query_terms if re.fullmatch(r"20\d{2}", term)}
    if requested_month is None and not requested_years:
        return chunks

    scoped = []
    for chunk in chunks:
        source_terms = set(normalize_query(chunk.get("text", "")).split())
        month_matches = requested_month is None or bool(
            source_terms.intersection({normalize_query(term) for term in requested_month})
        )
        year_matches = not requested_years or bool(source_terms.intersection(requested_years))
        if month_matches and year_matches:
            scoped.append(chunk)
    return scoped


def is_date_question(question: str) -> bool:
    return bool(set(normalize_query(question).split()).intersection(_DATE_TERMS))


def has_uncertain_ocr_for_dates(question: str, chunks: list[dict[str, Any]]) -> bool:
    """Flag date answers based on OCR whose confidence is low or unavailable."""
    if not is_date_question(question):
        return False
    for chunk in chunks:
        if not chunk.get("ocr"):
            continue
        confidence = chunk.get("ocr_confidence")
        try:
            confidence_value = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            confidence_value = None
        if confidence_value is None or confidence_value < 80:
            return True
        text = chunk.get("text", "")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) >= 3 and len(set(lines)) <= max(1, len(lines) // 2):
            return True
    return False


def ollama_error_payload(error: Exception) -> dict[str, str]:
    """Map local inference transport failures to actionable, non-sensitive SSE errors."""
    error_name = type(error).__name__
    if "Timeout" in error_name:
        return {
            "event": "error",
            "code": "ollama_timeout",
            "error": "The local language model timed out. Try again after the model has loaded.",
        }
    if "Connection" in error_name or "Connect" in error_name:
        return {
            "event": "error",
            "code": "ollama_unavailable",
            "error": "Cannot reach local Ollama at 127.0.0.1:11434. Start Ollama and verify the configured model is installed.",
        }
    return {
        "event": "error",
        "code": "ollama_error",
        "error": "The local language model could not complete this request. Check the Ollama service and logs.",
    }
