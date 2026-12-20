#!/usr/bin/env python3
"""Download a modern English corpus from Wikipedia for the lexicon.

The seed book gave the lexicon its size but its words are old. This script
collects the opening paragraphs of the most-read articles of several recent
days, so the lexicon also holds the words and the turns of phrase that people
use now. The text is plain English, current, and free to reuse (CC BY-SA).

Usage: python3 tools/fetch_modern_corpus.py corpus/modern.txt [--days N]
"""
import datetime
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://en.wikipedia.org/w/api.php"
TOP = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/top/"
       "en.wikipedia/all-access/{y}/{m}/{d}")
# Days before today (UTC) whose top-article lists are combined. The list is
# relative to the clock, so the download keeps working in later months; the
# pageview data lags about one day.
OFFSETS = (1, 5, 12, 19, 26)
MAX_TITLES = 400
UA = {"User-Agent": "IRIS-lexicon/1.0 (Kiba Labs; seed corpus builder)"}


def days_for(argv):
    """--days N keeps the N most recent days. Boot asks for one, so the
    download stays inside its time budget."""
    n = 3
    if "--days" in argv:
        n = int(argv[argv.index("--days") + 1])
    today = datetime.datetime.now(datetime.timezone.utc).date()
    return [(today - datetime.timedelta(days=off)).isoformat()
            for off in OFFSETS[:max(1, min(n, len(OFFSETS)))]]


def fetch(url):
    """GET a JSON answer, with longer waits when Wikipedia asks for slower use
    (HTTP 429) or has a short server error."""
    last = None
    for attempt in range(6):
        req = urllib.request.Request(url, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 500, 502, 503, 504):
                raise
            wait = e.headers.get("Retry-After")
            try:
                wait = float(wait)
            except (TypeError, ValueError):
                wait = 2.5 * (attempt + 1) ** 1.7
            time.sleep(min(max(wait, 2.0), 30.0))
        except Exception as e:
            last = e
            time.sleep(3.0 * (attempt + 1))
    raise last


def main() -> None:
    argv = sys.argv[1:]
    out_path = "corpus/modern.txt"
    if argv and not argv[0].startswith("--"):
        out_path = argv[0]

    # A title seen on several days and high in the list is the most useful
    # sample of current English, so the text starts with those articles.
    score = {}
    for day in days_for(argv):
        y, m, d = day.split("-")
        try:
            j = fetch(TOP.format(y=y, m=m, d=d))
            got = [a["article"].replace("_", " ")
                   for a in j["items"][0]["articles"]]
        except Exception as e:
            print("skip", day, e)
            continue
        print(day, len(got))
        for rank, title in enumerate(got):
            score[title] = score.get(title, 0.0) + 1.0 / (1.0 + rank / 25.0)

    titles = sorted(score, key=lambda t: -score[t])
    titles = [t for t in titles if t[:1].isalpha() and ":" not in t
              and not t.startswith(("List of", "Deaths in", "Timeline",
                                     "Index of", "Outline of", "Glossary"))]
    titles = titles[:MAX_TITLES]
    print("titles", len(titles))

    paragraphs = []
    for i in range(0, len(titles), 20):
        batch = titles[i:i + 20]
        try:
            q = urllib.parse.urlencode(
                {"action": "query", "format": "json", "prop": "extracts",
                 "explaintext": "1", "exintro": "1", "exlimit": "20",
                 "redirects": "1", "titles": "|".join(batch)})
            d = fetch(API + "?" + q)
        except Exception as e:
            print("skip batch", i, e)
            continue
        time.sleep(0.7)
        for page in d.get("query", {}).get("pages", {}).values():
            text = page.get("extract") or ""
            if len(text) >= 80:
                paragraphs.append(text)

    chars = sum(len(p) for p in paragraphs)
    print("articles", len(paragraphs), "chars", chars)
    if not paragraphs or chars < 1000:
        print("no modern text downloaded", file=sys.stderr)
        sys.exit(1)
    # Write only when the download has text, and swap the file in one step so
    # an interrupted run never leaves an empty corpus/modern.txt behind.
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n\n".join(paragraphs))
    os.replace(tmp, out_path)


if __name__ == "__main__":
    main()
