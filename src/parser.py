"""
Doca - PDF Parser & Enhanced OCR Engine
Extracts digital text from regulatory PDFs using PyMuPDF (fitz),
with automated high-resolution 300 DPI, grayscale, denoising, and Otsu thresholding
preprocessing fallback via Tesseract OCR (fra+ara).
Computes exact word-level OCR confidence scores.
"""

import os
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import pymupdf as fitz
import pytesseract
from PIL import Image, ImageFilter
import numpy as np


DEFAULT_TESSERACT_EXE = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe"
DEFAULT_TESSDATA = Path(__file__).resolve().parent.parent / "data" / "tessdata"


class DocumentParser:
    def __init__(
        self,
        tesseract_cmd: Optional[str] = None,
        tessdata_path: Optional[str] = None,
        languages: str = "fra+ara",
        min_page_chars: int = 40
    ):
        cmd = tesseract_cmd or str(DEFAULT_TESSERACT_EXE)
        if os.path.exists(cmd):
            pytesseract.pytesseract.tesseract_cmd = cmd
        
        self.tessdata_path = str(tessdata_path or DEFAULT_TESSDATA)
        self.languages = languages
        self.min_page_chars = min_page_chars

    def parse_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Parses a PDF file page by page.
        Extracts digital text if present; otherwise renders at 300 DPI,
        applies grayscale, denoising, Otsu thresholding, and runs OCR with confidence scoring.
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        doc = fitz.open(str(path))
        pages_data = []

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1

            # 1. Attempt digital text extraction
            raw_text = page.get_text("text").strip()
            ocr_used = False
            ocr_conf = None

            # 2. Check if page is a scan (sparse or zero text)
            if len(raw_text) < self.min_page_chars:
                ocr_text, avg_conf = self._preprocess_and_ocr(page)
                if len(ocr_text) > len(raw_text):
                    raw_text = ocr_text
                    ocr_used = True
                    ocr_conf = avg_conf

            clean_text = self._clean_text(raw_text)

            pages_data.append({
                "page_number": page_num,
                "text": clean_text,
                "char_count": len(clean_text),
                "ocr": ocr_used,
                "ocr_confidence": ocr_conf,
                "document_name": path.name,
                "file_path": str(path.resolve())
            })

        doc.close()
        return pages_data

    def _preprocess_and_ocr(self, page: fitz.Page) -> Tuple[str, Optional[float]]:
        """
        Renders page at 300 DPI, converts to grayscale, applies median denoising filter,
        applies Otsu binarization threshold, and computes average word confidence score.
        """
        try:
            # 1. Render at 300 DPI for high resolution
            pix = page.get_pixmap(dpi=300)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

            # 2. Convert to Grayscale
            gray = img.convert("L")

            # 3. Denoise with 3x3 median filter
            denoised = gray.filter(ImageFilter.MedianFilter(size=3))

            # 4. Otsu Thresholding
            arr = np.array(denoised)
            hist, _ = np.histogram(arr, bins=256, range=(0, 256))
            total = arr.size
            current_max, threshold = 0, 128
            sum_total = np.sum(np.arange(256) * hist)
            weight_bg, sum_bg = 0, 0
            for t in range(256):
                weight_bg += hist[t]
                if weight_bg == 0:
                    continue
                weight_fg = total - weight_bg
                if weight_fg == 0:
                    break
                sum_bg += t * hist[t]
                mean_bg = sum_bg / weight_bg
                mean_fg = (sum_total - sum_bg) / weight_fg
                var_between = weight_bg * weight_fg * ((mean_bg - mean_fg) ** 2)
                if var_between > current_max:
                    current_max = var_between
                    threshold = t

            bin_arr = (arr > threshold).astype(np.uint8) * 255
            bin_img = Image.fromarray(bin_arr)

            # 5. Run Tesseract with word confidence extraction
            data = pytesseract.image_to_data(
                bin_img,
                lang=self.languages,
                output_type=pytesseract.Output.DICT
            )
            confs = [float(c) for c in data.get("conf", []) if float(c) > -1]
            avg_conf = round(float(np.mean(confs)), 2) if confs else 0.0

            text = pytesseract.image_to_string(bin_img, lang=self.languages).strip()
            return text, avg_conf

        except Exception as e:
            # Graceful fallback to PyMuPDF embedded OCR if pytesseract encounters an issue
            try:
                tp = page.get_textpage_ocr(language=self.languages, tessdata=self.tessdata_path, dpi=300, full=True)
                return tp.extractText().strip(), None
            except Exception:
                return "", None

    @staticmethod
    def _clean_text(text: str) -> str:
        """Normalizes whitespaces, control characters, and linebreaks."""
        if not text:
            return ""
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
        lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in text.splitlines()]
        cleaned_lines = []
        for line in lines:
            if line or (cleaned_lines and cleaned_lines[-1]):
                cleaned_lines.append(line)
        return "\n".join(cleaned_lines).strip()
