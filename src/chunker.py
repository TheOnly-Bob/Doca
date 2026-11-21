"""
Doca - Article & Section Chunker
Segments parsed regulatory text strictly by article, decree section, or notice/bulletin boundaries.
Never chunks across article/section boundaries.
Every chunk retains complete provenance metadata:
document_name, page_number, article_id, has_explicit_article_id, institution,
country, language, ocr (bool), and ocr_confidence (float or None).
"""

import re
from typing import List, Dict, Any, Optional


# Regex patterns identifying section boundaries in French, Arabic, and English
SECTION_DELIMITERS = [
    # French & English Articles
    r'^(?:Article|Art\.?|Section|Sec\.?)\s*(\d+[a-zA-Z\-]*)',
    # Arabic Articles (الفصل / المادة)
    r'^(?:الفصل|فصل)\s*([0-9\u0660-\u0669]+[a-zA-Z\u0600-\u06FF\-]*)',
    r'^(?:المادة|مادة)\s*([0-9\u0660-\u0669]+[a-zA-Z\u0600-\u06FF\-]*)',
    # Notices / Bulletins / Announcements (Annonce / بلاغ / إعلان / مذكرة / Notice / Announcement)
    r'^(?:Annonce|بلاغ|إعلان|Avis|مذكرة|مذكّرة|Notice|Announcement|Bulletin|Memorandum)\s*([^\n\r:.]*)',
    # Schedules / Calendars (روزنامة / Calendrier / Schedule / Calendar)
    r'^(?:روزنامة|Calendrier|Schedule|Calendar|Academic\s+Calendar)\s*([^\n\r:.]*)',
    # Equivalence Tables (Tableau d'équivalences / Equivalence Table)
    r'^(?:Tableau\s+d[\'’]équivalences|Equivalence\s+Table[^\n\r]*)',
    # Chapters and Titles (الباب / Chapitre / Section / Chapter / Part)
    r'^(?:Chapitre|الباب|القسم|Section|Chapter|Part)\s*([0-9\u0660-\u0669IVXLCDM]+)',
]

COMBINED_HEADER_RE = re.compile(
    r'(' + '|'.join(SECTION_DELIMITERS) + r')',
    re.IGNORECASE | re.MULTILINE
)


class ArticleChunker:
    def __init__(self, default_institution: str = "ISI Kef / Université de Jendouba", default_country: str = "Tunisie"):
        self.default_institution = default_institution
        self.default_country = default_country

    def chunk_document(
        self,
        pages_data: List[Dict[str, Any]],
        institution: str = None,
        country: str = None
    ) -> List[Dict[str, Any]]:
        """
        Chunks pages by detected article or section headers.
        Preserves page boundaries and article IDs.
        """
        institution = institution or self.default_institution
        country = country or self.default_country

        all_chunks = []

        for page in pages_data:
            page_num = page["page_number"]
            doc_name = page["document_name"]
            text = page["text"].strip()
            ocr_flag = page.get("ocr", False)
            ocr_conf = page.get("ocr_confidence", None)

            if not text:
                continue

            page_chunks = self._chunk_page_text(
                text=text,
                doc_name=doc_name,
                page_num=page_num,
                institution=institution,
                country=country,
                ocr=ocr_flag,
                ocr_confidence=ocr_conf
            )
            all_chunks.extend(page_chunks)

        return all_chunks

    def _chunk_page_text(
        self,
        text: str,
        doc_name: str,
        page_num: int,
        institution: str,
        country: str,
        ocr: bool,
        ocr_confidence: Optional[float]
    ) -> List[Dict[str, Any]]:
        """Segments text from a single page into article/section-bounded chunks."""
        matches = list(COMBINED_HEADER_RE.finditer(text))

        # Case 1: No explicit section header on this page
        # Treat the entire page content as a single unified section/notice
        if not matches:
            header_id = self._infer_single_page_title(text, doc_name, page_num)
            lang = self._detect_language(text)
            has_explicit = bool(re.search(r'(?:Article|الفصل|المادة|بلاغ|Annonce|Avis|روزنامة|Notice|Announcement|Calendar|Schedule)', header_id, re.I))
            return [{
                "chunk_id": f"{doc_name}_p{page_num}_s1",
                "document_name": doc_name,
                "page_number": page_num,
                "article_id": header_id,
                "has_explicit_article_id": has_explicit,
                "institution": institution,
                "country": country,
                "language": lang,
                "ocr": ocr,
                "ocr_confidence": ocr_confidence,
                "text": text,
                "char_count": len(text)
            }]

        chunks = []
        # Case 2: Pre-header text on the page
        if matches[0].start() > 0:
            pre_text = text[:matches[0].start()].strip()
            if len(pre_text) > 30:
                header_id = self._infer_single_page_title(pre_text, doc_name, page_num)
                chunks.append({
                    "chunk_id": f"{doc_name}_p{page_num}_intro",
                    "document_name": doc_name,
                    "page_number": page_num,
                    "article_id": f"Préambule ({header_id})",
                    "has_explicit_article_id": False,
                    "institution": institution,
                    "country": country,
                    "language": self._detect_language(pre_text),
                    "ocr": ocr,
                    "ocr_confidence": ocr_confidence,
                    "text": pre_text,
                    "char_count": len(pre_text)
                })

        # Process each detected section
        for i, match in enumerate(matches):
            start = match.start()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            chunk_content = text[start:end].strip()

            header_match = match.group(0).strip()
            clean_header = self._clean_header_label(header_match)

            lang = self._detect_language(chunk_content)

            chunks.append({
                "chunk_id": f"{doc_name}_p{page_num}_art{i+1}",
                "document_name": doc_name,
                "page_number": page_num,
                "article_id": clean_header,
                "has_explicit_article_id": True,
                "institution": institution,
                "country": country,
                "language": lang,
                "ocr": ocr,
                "ocr_confidence": ocr_confidence,
                "text": chunk_content,
                "char_count": len(chunk_content)
            })

        return chunks

    @staticmethod
    def _clean_header_label(raw_header: str) -> str:
        """Cleans and standardizes the section header label."""
        cleaned = re.sub(r'\s+', ' ', raw_header).strip(' :.-')
        return cleaned[:60]

    @staticmethod
    def _infer_single_page_title(text: str, doc_name: str, page_num: int) -> str:
        """Derives a meaningful section title from the first non-empty lines."""
        lines = [line.strip() for line in text.splitlines() if len(line.strip()) > 3]
        if lines:
            first_line = lines[0]
            if len(first_line) > 50:
                first_line = first_line[:50] + "..."
            return first_line
        return f"{doc_name} (Page {page_num})"

    @staticmethod
    def _detect_language(text: str) -> str:
        """Detects whether chunk is predominantly Arabic, French, English, or Bilingual."""
        arabic_chars = len(re.findall(r'[\u0600-\u06FF]', text))
        latin_chars = len(re.findall(r'[a-zA-Z]', text))
        
        if arabic_chars > 0 and latin_chars > 0 and (arabic_chars / (arabic_chars + latin_chars) > 0.25) and (latin_chars / (arabic_chars + latin_chars) > 0.25):
            return "bilingual"
        elif arabic_chars > latin_chars:
            return "ara"
        else:
            # Distinguish English from French among Latin text
            eng_tokens = len(re.findall(r'\b(?:the|and|of|to|in|is|for|with|on|that|by|this|from|are|as|at|or|an|be|which|academic|regulations|student|students|course|examination|exams)\b', text, re.IGNORECASE))
            fra_tokens = len(re.findall(r'\b(?:le|la|les|du|des|et|en|pour|dans|avec|sur|au|aux|est|sont|une|un|par|ce|cette|ces|qui|que|matière|filière|étudiant|examen|scolarité)\b|[éèêëàâùûîïôç]', text, re.IGNORECASE))
            if eng_tokens > fra_tokens:
                return "eng"
            return "fra"
