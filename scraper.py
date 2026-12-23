import argparse
import csv
import io
import json
import time
from typing import Any, Dict, Optional

import requests


API = "https://dracor.org/api/v1"
CORPUS = "fre"
MIN_WORDS = 200

def get(url: str, *, accept: str = "application/json", timeout: int = 60, tries: int = 5, sleep_s: float = 1.0):
    last = None
    for attempt in range(tries):
        try:
            r = requests.get(url, headers={"accept": accept, "user-agent": "dracor-downloader/1.0"}, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as e:
            last = e
            time.sleep(sleep_s * (attempt + 1))
    raise RuntimeError(f"Failed GET {url}: {last}")
def safe_int(x: Any) -> Optional[int]:
    try:
        if x is None:
            return None
        x = str(x).strip()
        if x == "" or x.lower() == "nan":
            return None
        return int(float(x))
    except Exception:
        return None
def read_metadata_csv() -> list[Dict[str, Any]]:
    url = f"{API}/corpora/{CORPUS}/metadata"
    r = get(url, accept="text/csv", timeout=300)
    text = r.text
    f = io.StringIO(text)
    reader = csv.DictReader(f)
    return list(reader)
def fetch_play_info(name: str) -> Dict[str, Any]:
    url = f"{API}/corpora/{CORPUS}/plays/{name}"
    r = get(url, accept="application/json")
    return r.json()
def fetch_spoken_text(name: str) -> str:
    url = f"{API}/corpora/{CORPUS}/plays/{name}/spoken-text"
    r = get(url, accept="text/plain")
    return r.text or ""
def pick_field(d: Dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, "", [], {}):
            return d[k]
    return None
def main(start: int, end: int, out_jsonl: str, sleep_s: float, max_plays: Optional[int] = None):
    meta_rows = read_metadata_csv()
    filtered = []
    for row in meta_rows:
        yn = safe_int(row.get("yearNormalized"))
        if yn is None:
            continue
        if start <= yn <= end:
            filtered.append(row)
    filtered.sort(key=lambda r: (safe_int(r.get("yearNormalized")) or 999999, r.get("name") or ""))
    if max_plays:
        filtered = filtered[:max_plays]
    print(f"Metadata rows in range {start}-{end}: {len(filtered)}")
    kept = 0
    with open(out_jsonl, "w", encoding="utf-8") as out:
        for i, row in enumerate(filtered, 1):
            name = row.get("name")
            if not name:
                continue
            rec: Dict[str, Any] = {
                "corpus": CORPUS,
                "name": name,  
                "title": pick_field(row, "title", "titleEn", "titleDe", "titleFr"),
                "firstAuthor": pick_field(row, "firstAuthor", "author"),  
                "year": safe_int(row.get("year")),
                "yearNormalized": safe_int(row.get("yearNormalized")),
                "date": row.get("date") or None,
                "textClass": row.get("textClass") or None,
            }
            try:
                info = fetch_play_info(name)
                rec["normalizedGenre"] = pick_field(info, "normalizedGenre", "genreNormalized", "genre")
                rec["libretto"] = pick_field(info, "libretto")  

                if not rec.get("firstAuthor"):
                    rec["firstAuthor"] = pick_field(info, "firstAuthor", "author")
                if not rec.get("title"):
                    rec["title"] = pick_field(info, "title")
                if rec.get("yearNormalized") is None:
                    rec["yearNormalized"] = safe_int(pick_field(info, "yearNormalized", "year"))
            except Exception as e:
                rec["normalizedGenre"] = None
                rec["libretto"] = None
                rec["play_info_error"] = str(e)
            try:
                rec["spoken_text"] = fetch_spoken_text(name)
            except Exception as e:
                rec["spoken_text"] = ""
                rec["spoken_text_error"] = str(e)

            if len(rec["spoken_text"].split()) < MIN_WORDS:
                if "spoken_text_error" in rec:
                    print(f"[WARN] Failed to download {name}: {rec['spoken_text_error']}")
                time.sleep(sleep_s)
                continue
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1

            if i % 25 == 0:
                print(f"Processed {i}/{len(filtered)} (saved {kept})")
            time.sleep(sleep_s)
    print(f"Done. Saved {kept} plays to {out_jsonl}")
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1700)
    ap.add_argument("--end", type=int, default=1900)
    ap.add_argument("--out", type=str, default="corpus.jsonl")
    ap.add_argument("--sleep", type=float, default=0.2)
    ap.add_argument("--max", type=int, default=0, help="debug: limit number of plays (0 = no limit)")
    args = ap.parse_args()
    main(args.start, args.end, args.out, args.sleep, max_plays=(args.max or None))

