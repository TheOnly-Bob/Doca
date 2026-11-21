"""
doca_fetch_docs.py - polite document collector for Doca.

Crawls one or more institution websites (same domain only), finds links to
documents (PDF / Word / Excel), downloads them into data/docs/<institution>/
and writes data/docs/sources.csv (URL, file, size, sha256, date, status).

Usage (PowerShell, from the project folder):
    pip install requests beautifulsoup4
    python doca_fetch_docs.py --start https://www.isikef.rnu.tn --name isi_kef
    python doca_fetch_docs.py --start https://www.univ-jendouba.rnu.tn --name jendouba --max-pages 150

Good-citizen rules built in: obeys robots.txt, waits between requests,
stays on the start domain, skips files whose names suggest personal data
(student lists, grades, results). TLS verification is ON; if a site has a
broken certificate the script reports it and skips (it never disables checks).
Always review data/docs/ and sources.csv by hand before using anything.
"""
import argparse
import csv
import hashlib
import re
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

DOC_EXT = (".pdf", ".doc", ".docx", ".xls", ".xlsx", ".odt")
# Filenames that likely contain personal data: skipped on purpose.
PRIVACY_HINTS = re.compile(
    r"(liste|admis|resultat|résultat|notes?|pv[-_ ]|moyenne|affectation|"
    r"convocation|candidat|inscrits|ranking|classement|نتائج|قائمة|ناجح)",
    re.IGNORECASE,
)
USER_AGENT = "DocaStudentProject/1.0 (university assistant prototype; contact: student)"


def safe_name(url: str) -> str:
    name = unquote(Path(urlparse(url).path).name) or "document"
    name = re.sub(r"[^\w.\- ()àâçéèêëîïôûùüÿñæœ]", "_", name, flags=re.UNICODE)
    return name[:150]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, nargs="+", help="start URL(s), same domain crawled")
    ap.add_argument("--name", required=True, help="institution folder name, e.g. isi_kef")
    ap.add_argument("--out", default="data/docs", help="output root folder")
    ap.add_argument("--max-pages", type=int, default=100, help="max HTML pages to crawl")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    ap.add_argument("--max-mb", type=float, default=30, help="skip files larger than this")
    ap.add_argument("--dry-run", action="store_true", help="list documents, do not download")
    ap.add_argument("--allow-external", action="store_true",
                    help="also download documents linked on other domains (default: same domain only)")
    args = ap.parse_args()

    out_dir = Path(args.out) / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    sources_csv = Path(args.out) / "sources.csv"

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT

    # robots.txt per host
    robots = {}

    def allowed(url: str) -> bool:
        host = urlparse(url).netloc
        if host not in robots:
            rp = RobotFileParser()
            try:
                r = session.get(f"{urlparse(url).scheme}://{host}/robots.txt", timeout=15)
                rp.parse(r.text.splitlines() if r.status_code == 200 else [])
            except requests.RequestException:
                rp.parse([])
            robots[host] = rp
        return robots[host].can_fetch(USER_AGENT, url)

    allowed_hosts = {urlparse(u).netloc.lower().removeprefix("www.") for u in args.start}

    def same_site(url: str) -> bool:
        return urlparse(url).netloc.lower().removeprefix("www.") in allowed_hosts

    queue = deque(args.start)
    seen_pages = set(args.start)
    docs = {}  # url -> link text
    pages = 0

    print(f"[crawl] start={args.start} max_pages={args.max_pages}")
    while queue and pages < args.max_pages:
        url = queue.popleft()
        if not allowed(url):
            print(f"[robots] disallowed: {url}")
            continue
        time.sleep(args.delay)
        try:
            r = session.get(url, timeout=30)
        except requests.exceptions.SSLError as e:
            print(f"[ssl] certificate problem for {url}: {e}. Skipped (verification is not disabled).")
            continue
        except requests.RequestException as e:
            print(f"[warn] {url}: {e}")
            continue
        pages += 1
        ctype = r.headers.get("Content-Type", "")
        if "html" not in ctype:
            continue
        soup = BeautifulSoup(r.text, "html.parser")
        for a in soup.find_all("a", href=True):
            link = urldefrag(urljoin(url, a["href"]))[0]
            if not link.lower().startswith(("http://", "https://")):
                continue
            if link.lower().split("?")[0].endswith(DOC_EXT):
                if same_site(link) or args.allow_external:
                    docs.setdefault(link, a.get_text(" ", strip=True))
                else:
                    print(f"[external] skipped (other domain): {link}")
            elif same_site(link) and link not in seen_pages:
                seen_pages.add(link)
                queue.append(link)

    print(f"[crawl] pages visited: {pages}, documents found: {len(docs)}")

    rows = []
    for url, text in sorted(docs.items()):
        fname = safe_name(url)
        status = ""
        if PRIVACY_HINTS.search(fname) or PRIVACY_HINTS.search(text or ""):
            status = "SKIPPED_possible_personal_data"
        elif not allowed(url):
            status = "SKIPPED_robots"
        elif args.dry_run:
            status = "DRY_RUN"
        else:
            dest = out_dir / fname
            time.sleep(args.delay)
            try:
                with session.get(url, timeout=60, stream=True) as r:
                    r.raise_for_status()
                    size = int(r.headers.get("Content-Length") or 0)
                    if size > args.max_mb * 1024 * 1024:
                        status = "SKIPPED_too_large"
                    else:
                        h = hashlib.sha256()
                        total = 0
                        with open(dest, "wb") as f:
                            for chunk in r.iter_content(65536):
                                f.write(chunk)
                                h.update(chunk)
                                total += len(chunk)
                                if total > args.max_mb * 1024 * 1024:
                                    break
                        status = "OK" if total <= args.max_mb * 1024 * 1024 else "SKIPPED_too_large"
                        if status == "OK":
                            rows.append([url, str(dest), total, h.hexdigest(), text,
                                         datetime.now(timezone.utc).isoformat(timespec="seconds"), status])
                            print(f"[ok] {fname} ({total // 1024} KB)")
                            continue
                        dest.unlink(missing_ok=True)
            except requests.RequestException as e:
                status = f"ERROR_{type(e).__name__}"
        rows.append([url, "", 0, "", text, datetime.now(timezone.utc).isoformat(timespec="seconds"), status])
        print(f"[{status.lower()}] {fname}")

    new_file = not sources_csv.exists()
    with open(sources_csv, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["url", "local_file", "bytes", "sha256", "link_text", "retrieved_utc", "status",
                        "institution", "official_public?(fill by hand)"])
        for row in rows:
            w.writerow(row + [args.name, ""])
    print(f"[done] {sum(1 for r in rows if r[-1] == 'OK')} downloaded. Log: {sources_csv}")
    print("Review the files by hand: confirm each is official, public and current.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
