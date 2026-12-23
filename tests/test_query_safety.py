import unittest

from src.query_safety import (
    fast_response,
    is_academic_year_end_source,
    is_academic_year_end_question,
    detect_language,
    deduplicate_chunks,
    has_uncertain_ocr_for_dates,
    immediate_response,
    normalize_query,
    ocr_uncertainty_response,
    ocr_uncertainty_warning,
    ollama_error_payload,
    refusal_response,
    select_relevant_chunks,
    select_date_scope_chunks,
)


class QuerySafetyTests(unittest.TestCase):
    def test_exact_greetings_are_answered_without_model_intent(self):
        for phrase, language in (("hi", "eng"), ("bonjour!", "fra"), ("مرحبا", "ara")):
            with self.subTest(phrase=phrase):
                reply = fast_response(phrase)
                self.assertIsNotNone(reply)
                self.assertEqual(reply["intent"], "greeting")
                self.assertEqual(reply["language"], language)
                self.assertEqual(reply["answer"][:1], reply["answer"][:1].upper())

    def test_simple_language_capability_question_gets_fast_response(self):
        reply = fast_response("est ce que je peut parle en anglais avec toi ??")

        self.assertIsNotNone(reply)
        self.assertEqual(reply["intent"], "language")
        self.assertEqual(reply["language"], "fra")
        self.assertIn("anglais", reply["answer"])

    def test_arabic_language_capability_question_gets_arabic_fast_response(self):
        reply = fast_response("هل يمكنني التحدث باللغة الإنجليزية؟")

        self.assertIsNotNone(reply)
        self.assertEqual(reply["intent"], "language")
        self.assertEqual(reply["language"], "ara")
        self.assertIn("الإنجليزية", reply["answer"])

    def test_fast_intents_do_not_match_regulatory_questions(self):
        self.assertIsNone(fast_response("hello, when are the exams?"))
        self.assertIsNone(fast_response("Can I speak to admissions about exams?"))

    def test_generic_holiday_question_asks_for_missing_scope(self):
        reply = immediate_response("when the holiday came?")

        self.assertEqual(reply["intent"], "clarification")
        self.assertIn("Which holiday and academic year", reply["answer"])

    def test_capability_questions_are_answered_narrowly_and_locally(self):
        for phrase in (
            "wihth what u can help me",
            "what u can help me with",
            "what can you help me with?",
            "what u can answer",
            "what can you do",
            "what can u do",
            "what u can do",
            "what can you help me with",
            "what u can help me with",
        ):
            with self.subTest(phrase=phrase):
                reply = immediate_response(phrase)
                self.assertEqual(reply["intent"], "capability")
                self.assertEqual(reply["language"], "eng")
                self.assertIn("locally indexed official documents", reply["answer"])
                self.assertIn("limited to what those documents say", reply["answer"])
                self.assertIn("exam schedules", reply["answer"])

        french = immediate_response("En quoi peux-tu m'aider ?")
        self.assertEqual(french["language"], "fra")
        self.assertIn("documents officiels indexés localement", french["answer"])
        french_answer = immediate_response("Que pouvez-vous répondre ?")
        self.assertEqual(french_answer["intent"], "capability")
        self.assertEqual(french_answer["language"], "fra")
        self.assertIn("documents officiels indexés localement", french_answer["answer"])
        self.assertEqual(immediate_response("Que peux-tu faire ?")["intent"], "capability")
        self.assertEqual(immediate_response("Qu’est-ce que tu peux faire ?")["intent"], "capability")
        arabic = immediate_response("كيف يمكن أن تساعدني؟")
        self.assertEqual(arabic["language"], "ara")
        self.assertIn("الوثائق الرسمية المفهرسة", arabic["answer"])
        self.assertIsNone(immediate_response("Can you tell me the exam date?"))
        self.assertIsNone(immediate_response("What can you help me with about exam dates?"))
        self.assertIsNone(immediate_response("What are the registration rules?"))
        self.assertIsNone(immediate_response("Can you tell me what regulations govern exams?"))

    def test_broad_regulations_prompt_for_topic_and_university(self):
        reply = immediate_response("what are the regulations?")

        self.assertEqual(reply["intent"], "clarification")
        self.assertIn("Which topic", reply["answer"])
        self.assertIn("which university", reply["answer"])
        self.assertIn("indexed locally", reply["answer"])

    def test_relevance_gate_rejects_unrelated_passages(self):
        unrelated = [
            {"text": "Doctoral application requirements and master admission results."},
            {"text": "Article 4: registration in the masters program."},
        ]

        self.assertEqual(select_relevant_chunks("when does the holiday start?", unrelated), [])

    def test_relevance_gate_keeps_matching_passages_across_languages(self):
        chunk = {"text": "Calendrier des examens du premier semestre."}

        self.assertEqual(select_relevant_chunks("When are the first semester exams?", [chunk]), [chunk])

    def test_french_student_notice_variants_and_small_typo_match_both_concepts(self):
        notice_for_students = {"text": "Avis aux étudiants : calendrier des inscriptions."}
        announcement_for_students = {"text": "Annonce aux etudiants concernant les inscriptions."}
        student_note = {"text": "Note d'information aux étudiants."}
        unrelated_notice = {"text": "Avis relatif aux marchés publics."}
        unrelated_student_text = {"text": "Les étudiants suivent les examens du premier semestre."}
        for phrase in (
            "qui sont les avis aux etudinats",
            "quels sont les avis aux étudiants",
            "annonces aux étudiants",
            "notes aux etudiants",
            "what are les avis aux étudiants",
            "what are les avis aux etudiants",
            "what are les avis aux etudinats",
            "qui sont les avis aux étudiants",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(
                    select_relevant_chunks(
                        phrase,
                        [
                            notice_for_students,
                            announcement_for_students,
                            student_note,
                            unrelated_notice,
                            unrelated_student_text,
                        ],
                    ),
                    [notice_for_students, announcement_for_students, student_note],
                )
        title_only_notice = {
            "text": "Veuillez activer votre compte extranet.",
            "article_id": "Avis aux étudiants - Activation du compte extranet",
            "document_name": "{069B-example}.pdf",
        }
        unrelated_notice = {
            "text": "Avis relatif aux marchés publics.",
            "article_id": "Avis de marchés publics",
        }
        self.assertEqual(
            select_relevant_chunks("qui sont les avis aux étudiants", [title_only_notice, unrelated_notice]),
            [title_only_notice],
        )

    def test_registration_rules_query_matches_only_registration_evidence(self):
        registration_source = {
            "text": "Registration requirements must be completed through the student portal.",
        }
        unrelated_exam_source = {"text": "Examinations are scheduled at the end of semester."}
        french_registration_source = {
            "text": "Les conditions d'inscription doivent être respectées par l'étudiant.",
        }
        self.assertEqual(
            select_relevant_chunks(
                "what are the registration rules",
                [registration_source, unrelated_exam_source],
            ),
            [registration_source],
        )
        self.assertEqual(
            select_relevant_chunks(
                "quelles sont les règles d'inscription",
                [french_registration_source, unrelated_exam_source],
            ),
            [french_registration_source],
        )
        self.assertEqual(
            select_relevant_chunks(
                "registration rules",
                [registration_source, unrelated_exam_source],
            ),
            [registration_source],
        )

    def test_duplicate_chunks_deduplicate_by_document_page_article_only(self):
        first = {"document_name": "calendar.pdf", "page_number": 1, "article_id": "Calendar"}
        duplicate = {"document_name": "CALENDAR.pdf", "page_number": 1, "article_id": "calendar"}
        other_page = {"document_name": "calendar.pdf", "page_number": 2, "article_id": "Calendar"}
        self.assertEqual(deduplicate_chunks([first, duplicate, other_page]), [first, other_page])

    def test_institution_structure_question_clarifies_indexed_scope(self):
        for phrase in (
            "what are the institutes that belongs to jendouba university",
            "Quels sont les instituts qui font partie de l'université de Jendouba ?",
        ):
            with self.subTest(phrase=phrase):
                self.assertIsNone(immediate_response(phrase))
                answer = refusal_response(phrase)
                self.assertIn(
                    "indexed university documents" if detect_language(phrase) == "eng" else "documents universitaires indexés",
                    answer,
                )
                self.assertIn(
                    "complete structure" if detect_language(phrase) == "eng" else "structure complète",
                    answer,
                )

        supported_unit = {
            "text": "Liste des instituts rattachés à l'université de Jendouba.",
            "institution": "Université de Jendouba",
        }
        other_university_unit = {
            "text": "Liste des instituts rattachés à l'université.",
            "institution": "Université de Sousse",
        }
        unrelated = {"text": "Calendrier des examens du second semestre."}
        self.assertEqual(
            select_relevant_chunks(
                "what are the institutes that belongs to jendouba university",
                [supported_unit, other_university_unit, unrelated],
            ),
            [supported_unit],
        )
        self.assertEqual(
            select_relevant_chunks(
                "Quels sont les instituts qui font partie de l'université de Jendouba ?",
                [supported_unit, other_university_unit],
            ),
            [supported_unit],
        )

    def test_broad_tunisian_university_regulation_question_asks_scope(self):
        reply = immediate_response("qui sont les réglementations universitaires tunisiennes")

        self.assertEqual(reply["intent"], "clarification")
        self.assertEqual(reply["language"], "fra")
        self.assertIn("examens", reply["answer"])
        self.assertIn("quelle université", reply["answer"])
        self.assertIn("documents officiels indexés localement", reply["answer"])

    def test_academic_year_end_requires_explicit_year_end_source_not_exam_dates(self):
        question = "when we finish the year"
        exam_dates = {"text": "Exams run from June 7 to June 30 during the academic year."}
        year_end = {"text": "The academic year ends on July 15."}
        french_year_end = {"text": "La fin de l'année universitaire est fixée au 15 juillet."}

        self.assertTrue(is_academic_year_end_question(question))
        self.assertFalse(is_academic_year_end_source(exam_dates["text"]))
        self.assertTrue(is_academic_year_end_source(year_end["text"]))
        self.assertEqual(
            select_relevant_chunks(question, [exam_dates, year_end]),
            [year_end],
        )
        self.assertEqual(
            select_relevant_chunks("quand se termine l'année universitaire", [french_year_end]),
            [french_year_end],
        )
        self.assertEqual(select_relevant_chunks(question, [exam_dates]), [])
        self.assertIn("exam dates alone", refusal_response(question))

    def test_date_scope_rejects_january_request_against_june_source(self):
        source = {
            "text": "The examinations run in June 2027.",
            "ocr": False,
        }
        retrieved = select_relevant_chunks("Where are the January exams?", [source])

        self.assertEqual(retrieved, [source])
        self.assertEqual(select_date_scope_chunks("Where are the January exams?", retrieved), [])

    def test_explicit_year_must_match_source(self):
        source = {"text": "Exam schedule for June 2027."}

        self.assertEqual(
            select_date_scope_chunks("When are the exams in 2026?", [source]),
            [],
        )

    def test_abstention_does_not_invent_an_office_or_university(self):
        answer = refusal_response("Where are the January exams?")

        self.assertIn("administration", answer)
        self.assertNotIn("Jendouba", answer)
        self.assertNotIn("office", answer.lower())

    def test_date_answers_from_low_or_unknown_confidence_ocr_are_uncertain(self):
        question = "When are the exams?"
        self.assertTrue(has_uncertain_ocr_for_dates(question, [{"ocr": True, "ocr_confidence": None}]))
        self.assertTrue(has_uncertain_ocr_for_dates(question, [{"ocr": True, "ocr_confidence": 64}]))
        self.assertTrue(has_uncertain_ocr_for_dates(
            question,
            [{"ocr": True, "ocr_confidence": 90, "ocr_warning": "OCR text, verify in the original"}],
        ))
        self.assertFalse(has_uncertain_ocr_for_dates(question, [{"ocr": True, "ocr_confidence": 91}]))
        self.assertFalse(has_uncertain_ocr_for_dates("Who can register?", [{"ocr": True}]))
        self.assertIn("can't confirm the date", ocr_uncertainty_response(question))
        self.assertIn("open the cited page", ocr_uncertainty_warning(question))
        repeated_text = "Exam dates\nJune 7\nJune 7\nJune 7"
        self.assertTrue(has_uncertain_ocr_for_dates(
            question,
            [{"ocr": True, "ocr_confidence": 90, "text": repeated_text}],
        ))

    def test_ollama_transport_errors_are_actionable_and_not_raw_exceptions(self):
        class ConnectionError(Exception):
            pass

        payload = ollama_error_payload(ConnectionError("raw socket details"))
        self.assertEqual(payload["code"], "ollama_unavailable")
        self.assertNotIn("raw socket details", payload["error"])

    def test_normalization_strips_accents_and_punctuation(self):
        self.assertEqual(normalize_query("Bonjours?!"), "bonjours")


if __name__ == "__main__":
    unittest.main()
