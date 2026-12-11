#!/usr/bin/env python3
"""Download a modern English corpus from Wikipedia for the lexicon.

The seed book gave the lexicon its size but its words are old. This script
collects the opening paragraphs of the most-read articles of several recent
days, so the lexicon also holds the words and the turns of phrase that people
use now. The text is plain English, current, and free to reuse (CC BY-SA).

Usage: python3 tools/fetch_modern_corpus.py /tmp/modern.txt
"""
import json
import sys
import time
import urllib.parse
import urllib.request

API = "https://en.wikipedia.org/w/api.php"
# Days inside the last 30 days that mostviewed accepts. Three days give a wide
# mix of news, sport, film, science and the year's deaths.
DAYS = ["2026-12-01", "2026-11-18", "2026-10-27"]
UA = {"User-Agent": "IRIS-lexicon/1.0 (Kiba Labs; seed corpus builder)"}


def get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(4):
        req = urllib.request.Request(url, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except Exception:
            if attempt == 3:
                raise
            # The API asks for slower use when it answers 429.
            time.sleep(4.0 * (attempt + 1))
    raise RuntimeError("unreachable")


def titles_for(day):
    out, cont = [], {}
    while len(out) < 500:
        p = {"action": "query", "format": "json", "list": "mostviewed",
             "pvimlimit": "500"}
        if cont:
            p.update(cont)
        try:
            d = get(p)
        except Exception:
            break
        for item in d.get("query", {}).get("mostviewed", []):
            out.append(item["title"])
        if "continue" not in d:
            break
        cont = d["continue"]
    return out


def main() -> None:
    # A title seen on several days and high in the list is the most useful
    # sample of current English, so the text starts with those articles.
    score = {}
    for day in DAYS:
        try:
            d = get({"action": "query", "format": "json", "list": "mostviewed",
                     "pvimlimit": "500", "pvimmetric": "pageviews",
                     "pvimstart": day, "pvimend": day})
            got = [i["title"] for i in d.get("query", {}).get("mostviewed", [])]
        except Exception as e:
            print("skip", day, e)
            continue
        print(day, len(got))
        for rank, title in enumerate(got):
            score[title] = score.get(title, 0.0) + 1.0 / (1.0 + rank / 25.0)

    titles = sorted(score, key=lambda t: -score[t])
    titles = [t for t in titles if t[:1].isalpha()
              and not t.startswith(("List of", "Deaths in", "Timeline",
                                     "Index of", "Outline of", "Glossary"))]
    print("titles", len(titles))

    paragraphs = []
    for i in range(0, len(titles), 20):
        batch = titles[i:i + 20]
        try:
            d = get({"action": "query", "format": "json", "prop": "extracts",
                     "explaintext": "1", "exintro": "1", "exlimit": "20",
                     "redirects": "1", "titles": "|".join(batch)})
        except Exception as e:
            print("skip batch", i, e)
            continue
        time.sleep(0.6)
        for page in d.get("query", {}).get("pages", {}).values():
            text = page.get("extract") or ""
            if text:
                paragraphs.append(text)

    with open(sys.argv[1] if len(sys.argv) > 1 else "/tmp/modern.txt",
              "w", encoding="utf-8") as f:
        f.write("\n\n".join(paragraphs))
    print("articles", len(paragraphs), "chars", sum(len(p) for p in paragraphs))


if __name__ == "__main__":
    main()
