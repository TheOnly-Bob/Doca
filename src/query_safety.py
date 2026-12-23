"""Deterministic conversational and evidence-safety helpers for Doca queries."""

import re
import unicodedata
from typing import Any


_TOKEN_RE = re.compile(
    r"[a-z0-9]+|[\u0621-\u063a\u0641-\u064a\u066e-\u06d3\u06fa-\u06fc]+",
    re.IGNORECASE,
)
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
    {"student", "students", "etudiant", "etudiants", "étudiant", "étudiants", "etudinats", "طالب", "طلبة", "طلاب"},
    {"registration", "registrations", "enrolment", "enrollment", "inscription", "inscriptions", "inscrire", "تسجيل"},
    {"rule", "rules", "requirement", "requirements", "condition", "conditions", "règle", "règles", "exigence", "exigences", "شرط", "شروط"},
    {"admission", "admissions", "candidature", "candidatures", "قبول", "ترشح"},
    {"master", "masters", "mastère", "mastere", "ماجستير", "ماستر"},
    {"fee", "fees", "tuition", "frais", "معاليم", "رسوم"},
    {"notice", "notices", "avis", "annonce", "annonces", "note", "notes", "communique", "communiques", "بلاغ", "إعلان"},
    {"institute", "institutes", "institut", "instituts", "faculty", "faculties", "faculte", "facultes", "college", "colleges", "établissement", "etablissement", "establishment"},
)
_HOLIDAY_TERMS = {"holiday", "holidays", "vacation", "vacations", "vacance", "vacances", "conge", "conges", "عطلة", "عطل"}
_STUDENT_TERMS = {"student", "students", "etudiant", "etudiants", "etudinats", "طالب", "طلبة", "طلاب"}
_NOTICE_TERMS = {"notice", "notices", "avis", "annonce", "annonces", "note", "notes", "communique", "communiques", "بلاغ", "إعلان"}
_YEAR_END_ACTIONS = {
    "end", "ends", "ending", "finish", "finishes", "finished", "complete",
    "completes", "completed", "conclude", "concludes", "concluded",
    "fin", "termine", "terminer", "terminee", "acheve", "achever",
    "نهاية", "تنتهي", "ينتهي",
}
_YEAR_TERMS = {"year", "academic", "university", "school", "annee", "universitaire", "scolaire", "سنة", "السنة", "جامعية", "الجامعية"}
_REGULATION_TERMS = {"regulation", "regulations", "reglement", "reglements", "reglementation", "reglementations", "rule", "rules", "règlement", "réglementation"}
_SPECIFIC_TOPIC_TERMS = _STUDENT_TERMS | _NOTICE_TERMS | {
    "exam", "exams", "examen", "examens", "examination", "registration",
    "inscription", "inscriptions", "admission", "admissions", "fees", "frais",
    "scholarship", "bourse", "calendar", "calendrier",
}
_UNIVERSITY_UNIT_TERMS = {
    "institute", "institutes", "institut", "instituts", "faculty", "faculties",
    "faculte", "facultes", "component", "components", "composante", "composantes",
    "establishment", "establishments", "etablissement", "etablissements",
}
_STRUCTURE_QUERY_FILLER = {
    "belongs", "belong", "part", "partie", "font", "fait", "faire", "university",
    "universities", "universite", "universites", "universitaire", "universitaires",
    "school", "that", "sont", "quel", "quels", "quelle", "quelles", "qui",
} | _UNIVERSITY_UNIT_TERMS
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


def is_academic_year_end_question(question: str) -> bool:
    """Recognize requests for the end of the academic year, not exam dates."""
    terms = set(normalize_query(question).split())
    return bool(terms.intersection(_YEAR_END_ACTIONS) and terms.intersection(_YEAR_TERMS))


def needs_university_structure_clarification(question: str) -> bool:
    """Keep general institution membership questions within local source coverage."""
    normalized = normalize_query(question)
    terms = set(normalized.split())
    asks_about_units = bool(terms.intersection({
        "institute", "institutes", "institut", "instituts", "faculty", "faculties",
        "faculte", "facultes", "component", "components", "composante", "composantes",
        "establishment", "establishments", "etablissement", "etablissements",
    }))
    asks_membership = bool(re.search(
        r"\b(?:belong to|belongs to|part of|make up|compose|comprise|font partie|fait partie|composent|constituent)\b",
        normalized,
    ))
    return asks_about_units and asks_membership


def needs_regulation_scope_clarification(question: str) -> bool:
    """Recognize broad requests for regulations that lack a topic or institution."""
    terms = set(normalize_query(question).split())
    asks_what = bool(terms.intersection({"what", "which", "quelles", "quels", "que", "qui"}))
    asks_about_regulations = bool(terms.intersection(_REGULATION_TERMS))
    has_specific_topic = bool(terms.intersection(_SPECIFIC_TOPIC_TERMS))
    return asks_what and asks_about_regulations and not has_specific_topic


def deduplicate_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first retrieved chunk per document/page/article identity."""
    unique = []
    seen = set()
    for chunk in chunks:
        document = str(chunk.get("document_name", "")).strip()
        page = chunk.get("page_number")
        if not document or page is None:
            unique.append(chunk)
            continue
        identity = (
            document.casefold(),
            page,
            str(chunk.get("article_id", "")).casefold(),
        )
        if identity in seen:
            continue
        seen.add(identity)
        unique.append(chunk)
    return unique


def is_academic_year_end_source(text: str) -> bool:
    """Require a source to explicitly connect a year with its end or completion."""
    normalized = normalize_query(text)
    patterns = (
        r"\bend of (?:the )?(?:(?:academic|university|school) )?year\b",
        r"\b(?:(?:academic|university|school) )?year (?:ends|ending|finishes|is over|concludes|is completed)\b",
        r"\bfin de (?:l annee )?(?:universitaire|scolaire|annee)\b",
        r"\bfin de l annee\b",
        r"\bannee (?:universitaire|scolaire) (?:se )?(?:termine|terminee|acheve|achevee)\b",
        r"\b(?:نهاية السنة الجامعية|السنة الجامعية تنتهي|تنتهي السنة الجامعية)\b",
    )
    return any(re.search(pattern, normalized) for pattern in patterns)


def ocr_uncertainty_warning(question: str) -> str:
    language = detect_language(question)
    return {
        "eng": "Relevant source found, but its scanned text has low or unreliable OCR. No exact dates are confirmed; open the cited page and verify the original document.",
        "fra": "Une source pertinente a été trouvée, mais son texte numérisé présente une OCR peu fiable. Aucune date précise n’est confirmée ; ouvrez la page citée et vérifiez le document original.",
        "ara": "عُثر على مصدر ذي صلة، لكن النص الممسوح ضوئياً غير موثوق. لم يتم تأكيد أي تواريخ؛ افتح الصفحة المستشهد بها وتحقق من الوثيقة الأصلية.",
    }[language]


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


def capability_response(question: str) -> dict[str, str] | None:
    """Answer narrowly phrased general capability questions without retrieval."""
    normalized = normalize_query(question)
    if not normalized:
        return None
    normalized = re.sub(r"\bu\b", "you", normalized)
    normalized = re.sub(r"\bwihth\b", "with", normalized)
    normalized = re.sub(r"\bwhat you can do\b", "what can you do", normalized)

    english_patterns = (
        r"\bwhat (?:can|could) you help me(?: with)?\b",
        r"\bwhat you can help me(?: with)?\b",
        r"\bwith what you can help me\b",
        r"\bwhat (?:can|could) you help with\b",
        r"\bwhat (?:can|could) you answer(?: me)?\b",
        r"\bwhat you can answer\b",
        r"\bwhat (?:can|could) you do\b",
    )
    french_patterns = (
        r"\ben quoi peux tu m aider\b",
        r"\btu peux m aider pour quoi\b",
        r"\bque peux tu faire\b",
        r"\bcomment peux tu m aider\b",
        r"\ben quoi pouvez vous m aider\b",
        r"\bque pouvez vous repondre\b",
        r"\ba quoi pouvez vous repondre\b",
        r"\bque peux tu faire\b",
        r"\bque pouvez vous faire\b",
        r"\bqu est ce que tu peux faire\b",
    )
    arabic_phrases = (
        "كيف يمكن ان تساعدني",
        "بماذا يمكنك مساعدتي",
        "ما الذي يمكنك مساعدتي فيه",
    )
    language: str | None = None
    if any(re.fullmatch(pattern, normalized) for pattern in english_patterns):
        language = "eng"
    elif any(re.fullmatch(pattern, normalized) for pattern in french_patterns):
        language = "fra"
    elif normalized in arabic_phrases:
        language = "ara"
    if language is None:
        return None

    answer = {
        "eng": (
            "I can search locally indexed official documents for Tunisian university calendars and exam schedules, "
            "student notices, registration rules, and regulations. Those are examples of topics, not a guarantee "
            "that a source is available; my answers are limited to what those documents say. Tell me the university and topic so I can check."
        ),
        "fra": (
            "Je peux rechercher dans les documents officiels indexés localement des calendriers universitaires et d’examens, "
            "des avis aux étudiants, des règles d’inscription et des règlements. Ce sont des exemples de sujets, pas la garantie "
            "qu’une source soit disponible ; mes réponses se limitent à leur contenu. Précisez l’université et le sujet pour que je vérifie."
        ),
        "ara": (
            "يمكنني البحث في الوثائق الرسمية المفهرسة محلياً عن الروزنامات الجامعية ومواعيد الامتحانات وإعلانات الطلبة "
            "وقواعد التسجيل والأنظمة. هذه أمثلة وليست ضماناً بتوفر مصدر؛ إجاباتي تقتصر على محتوى تلك الوثائق. حدّد الجامعة والموضوع لأتحقق."
        ),
    }[language]
    return {"intent": "capability", "language": language, "answer": answer}


def needs_scope_clarification(question: str) -> bool:
    """Ask for missing holiday context rather than guessing which calendar applies."""
    terms = set(normalize_query(question).split())
    return bool(terms.intersection(_HOLIDAY_TERMS))


def immediate_response(question: str) -> dict[str, str] | None:
    """Return a no-model response for conversation or underspecified requests."""
    response = fast_response(question)
    if response:
        return response
    response = capability_response(question)
    if response:
        return response
    language = detect_language(question)
    if needs_regulation_scope_clarification(question):
        answer = {
            "eng": (
                "Which topic do you mean—exams, registration, student notices, or another rule—and for which university? "
                "I can only summarize official documents indexed locally."
            ),
            "fra": (
                "De quel sujet s’agit-il — examens, inscriptions, avis aux étudiants ou une autre règle — et pour quelle université ? "
                "Je peux uniquement résumer les documents officiels indexés localement."
            ),
            "ara": (
                "ما الموضوع المقصود — الامتحانات أو التسجيل أو إعلانات الطلبة أو قاعدة أخرى — ولأي جامعة؟ "
                "يمكنني تلخيص الوثائق الرسمية المفهرسة محلياً فقط."
            ),
        }[language]
        return {"intent": "clarification", "language": language, "answer": answer}
    if needs_scope_clarification(question):
        answer = {
            "eng": "Which holiday and academic year do you mean? Doca can only confirm dates from official university documents indexed locally.",
            "fra": "De quelles vacances et de quelle année universitaire parlez-vous ? Doca ne peut confirmer que les dates présentes dans les documents officiels indexés localement.",
            "ara": "ما هي العطلة والسنة الجامعية المقصودتان؟ لا يمكن لدوكا تأكيد التواريخ إلا من الوثائق الجامعية الرسمية المفهرسة محلياً.",
        }[language]
        return {"intent": "clarification", "language": language, "answer": answer}
    return None


def refusal_response(question: str) -> str:
    language = detect_language(question)
    if needs_university_structure_clarification(question):
        return {
            "eng": (
                "I couldn't verify the institutes in the local official documents. Doca can only list units explicitly "
                "named in indexed university documents; it can't infer a university's complete structure."
            ),
            "fra": (
                "Je n’ai pas pu vérifier les instituts dans les documents officiels locaux. Doca ne peut citer que les composantes "
                "explicitement nommées dans les documents universitaires indexés, pas déduire la structure complète d’une université."
            ),
            "ara": (
                "لم أتمكن من التثبت من المعاهد في الوثائق الرسمية المحلية. لا يمكن لدوكا ذكر إلا المكوّنات المسماة صراحةً "
                "في الوثائق الجامعية المفهرسة، ولا تستنتج الهيكل الكامل للجامعة."
            ),
        }[language]
    if is_academic_year_end_question(question):
        return {
            "eng": (
                "I couldn't find a local official source that states when the academic year ends. "
                "Please specify the university and academic year; exam dates alone don't establish the year-end date."
            ),
            "fra": (
                "Je n’ai pas trouvé de source officielle locale indiquant la fin de l’année universitaire. "
                "Précisez l’université et l’année universitaire ; les dates d’examens ne suffisent pas à établir cette date."
            ),
            "ara": (
                "لم أجد في الوثائق المحلية الرسمية مصدراً يحدد نهاية السنة الجامعية. "
                "يرجى تحديد الجامعة والسنة الجامعية؛ فتاريخ الامتحانات وحده لا يحدد نهاية السنة."
            ),
        }[language]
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
    terms = set()
    for token in normalize_query(text).split():
        if len(token) <= 2 or token in stopwords or token.isdigit():
            continue
        token = {"etudinats": "etudiant", "etudinat": "etudiant"}.get(token, token)
        terms.add(token)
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
    if is_academic_year_end_question(question):
        return [
            chunk for chunk in chunks
            if is_academic_year_end_source(chunk.get("text", ""))
        ]

    query_terms = _expand_terms(_query_terms(question))
    if not query_terms:
        return []
    student_notice_query = (
        bool(query_terms.intersection(_STUDENT_TERMS))
        and bool(query_terms.intersection(_NOTICE_TERMS))
    )
    structure_query = (
        bool(query_terms.intersection(_UNIVERSITY_UNIT_TERMS))
        and needs_university_structure_clarification(question)
    )
    structure_subject_terms = _query_terms(question) - _STRUCTURE_QUERY_FILLER
    relevant = []
    for chunk in chunks:
        if structure_query and structure_subject_terms:
            source_terms = _query_terms(
                f"{chunk.get('institution', '')} {chunk.get('text', '')}"
            )
            if not structure_subject_terms.issubset(source_terms):
                continue
        searchable_source = " ".join(
            str(chunk.get(field, ""))
            for field in ("article_id", "document_name", "text")
        )
        chunk_terms = _expand_terms(_query_terms(searchable_source))
        if student_notice_query:
            if not (
                chunk_terms.intersection(_STUDENT_TERMS)
                and chunk_terms.intersection(_NOTICE_TERMS)
            ):
                continue
        elif not query_terms.intersection(chunk_terms):
            continue
        relevant.append(chunk)
    return relevant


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
    return (
        is_academic_year_end_question(question)
        or bool(set(normalize_query(question).split()).intersection(_DATE_TERMS))
    )


def has_uncertain_ocr_for_dates(question: str, chunks: list[dict[str, Any]]) -> bool:
    """Flag date answers based on OCR whose confidence is low or unavailable."""
    if not is_date_question(question):
        return False
    for chunk in chunks:
        if not chunk.get("ocr"):
            continue
        if chunk.get("ocr_warning"):
            return True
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
