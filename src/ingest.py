"""
Doca - Document Ingestion CLI & Pipeline
Parses all regulatory PDFs from data/docs/ with high-resolution 300 DPI preprocessing
and Tesseract OCR word-confidence calculation. Generates detailed document-level
inspection tables and saves structured chunks to data/ingested_chunks.json.
"""

import os
import sys
import json
import yaml
from pathlib import Path
from typing import List, Dict, Any
from tabulate import tabulate

from src.parser import DocumentParser
from src.chunker import ArticleChunker
from src.offline_guard import assert_offline_runtime


def load_config() -> dict:
    config_path = Path(__file__).resolve().parent.parent / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def determine_metadata(file_path: Path, config: dict) -> tuple[str, str]:
    path_str = str(file_path).lower()
    if any(k in path_str for k in ["algerie", "algeria", "dz", "tarf", "annaba", "souk"]):
        alg_cfg = config.get("institutions", {}).get("algeria", {})
        return (
            alg_cfg.get("name", "Université Partenaire Algérienne (El Tarf / Annaba)"),
            alg_cfg.get("country", "Algérie")
        )
    tun_cfg = config.get("institutions", {}).get("tunisia", {})
    return (
        tun_cfg.get("name", "ISI Kef / Université de Jendouba"),
        tun_cfg.get("country", "Tunisie")
    )


def run_ingestion(docs_dir: str = None) -> List[Dict[str, Any]]:
    config = load_config()
    assert_offline_runtime()

    base_dir = Path(__file__).resolve().parent.parent
    docs_path = Path(docs_dir) if docs_dir else (base_dir / "data" / "docs")
    
    if not docs_path.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_path}")

    tesseract_cmd = config.get("ocr", {}).get("tesseract_cmd")
    tessdata_path = base_dir / "data" / "tessdata"

    parser = DocumentParser(
        tesseract_cmd=tesseract_cmd,
        tessdata_path=str(tessdata_path),
        languages=config.get("ocr", {}).get("languages", "fra+ara"),
        min_page_chars=config.get("ocr", {}).get("min_page_chars", 40)
    )
    chunker = ArticleChunker()

    pdf_files = list(docs_path.glob("**/*.pdf"))
    if not pdf_files:
        print(f"[Doca Ingest] No PDF files found in {docs_path}")
        return []

    print(f"[Doca Ingest] Processing {len(pdf_files)} PDF(s) in {docs_path}...\n")
    
    all_chunks = []
    table_rows = []

    for pdf in sorted(pdf_files):
        institution, country = determine_metadata(pdf, config)
        pages = parser.parse_pdf(str(pdf))
        chunks = chunker.chunk_document(pages, institution=institution, country=country)

        total_pages = len(pages)
        ocr_pages = sum(1 for p in pages if p.get("ocr", False))
        native_pages = total_pages - ocr_pages
        chunks_count = len(chunks)
        chunks_with_art = sum(1 for c in chunks if c.get("has_explicit_article_id", False))

        # OCR confidence averages across OCR chunks
        ocr_confs = [c["ocr_confidence"] for c in chunks if c.get("ocr") and c.get("ocr_confidence") is not None]
        avg_conf_str = f"{round(sum(ocr_confs) / len(ocr_confs), 2)}%" if ocr_confs else "n/a (native)"

        table_rows.append([
            pdf.name,
            total_pages,
            f"{native_pages} native / {ocr_pages} OCR",
            chunks_count,
            chunks_with_art,
            avg_conf_str
        ])

        all_chunks.extend(chunks)

    # Save structured chunks
    output_path = base_dir / "data" / "ingested_chunks.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    headers = [
        "Document Name",
        "Total Pages",
        "Extraction Mode",
        "Chunks Generated",
        "With Article ID",
        "Avg OCR Confidence"
    ]
    
    print(tabulate(table_rows, headers=headers, tablefmt="github"))
    print(f"\n[Doca Ingest] Saved {len(all_chunks)} chunks to {output_path}")

    return all_chunks


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding='utf-8')
    run_ingestion()
