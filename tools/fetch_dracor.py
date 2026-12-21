#!/usr/bin/env python3
"""Download spoken dialogue from the CC0 American Drama Corpus on DraCor.

The DraCor API serves each play's spoken text (without stage directions or
speaker names). The script checks each play's TEI licence first and keeps only
CC0 or public-domain plays, so the corpus stays open for any use.

Usage:
  python3 tools/fetch_dracor.py corpus/dracor_am.txt [--corpus am] [--limit N]
"""
import json
import os
import re
import sys
import time
import urllib.request

API = "https://dracor.org/api/v1"
UA = {"User-Agent": "IRIS-lexicon/1.0 (Kiba Labs; open corpus builder)"}
FREE_LICENCE = re.compile(r"publicdomain/zero|creativecommons\.org/publicdomain|CC0", re.I)


def get(url: str) -> bytes:
    last = None
    for attempt in range(5):
        req = urllib.request.Request(url, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except Exception as e:
            last = e
            time.sleep(2.0 * (attempt + 1))
    raise last


def arg_value(argv, flag, default):
    return argv[argv.index(flag) + 1] if flag in argv else default


def main() -> None:
    argv = sys.argv[1:]
    out_path = "corpus/dracor_am.txt"
    if argv and not argv[0].startswith("--"):
        out_path = argv[0]
    corpus = arg_value(argv, "--corpus", "am")
    limit = int(arg_value(argv, "--limit", "100000"))

    listing = json.loads(get(f"{API}/corpora/{corpus}"))
    plays = listing.get("plays", [])[:limit]
    print("plays", len(plays))

    texts = []
    kept, skipped = 0, 0
    for play in plays:
        name = play["name"]
        try:
            tei = get(f"{API}/corpora/{corpus}/plays/{name}/tei").decode("utf-8", "replace")
            lic = re.search(r"<licence[^>]*>([^<]+)</licence>", tei)
            target = re.search(r"<licence[^>]*target=\"([^\"]+)\"", tei)
            label = (lic.group(1) if lic else "") + " " + (target.group(1) if target else "")
            if not FREE_LICENCE.search(label):
                skipped += 1
                continue
            spoken = get(f"{API}/corpora/{corpus}/plays/{name}/spoken-text").decode("utf-8", "replace")
        except Exception as e:
            print("skip", name, e)
            skipped += 1
            continue
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in spoken.splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            skipped += 1
            continue
        texts.append("\n\n".join(lines))
        kept += 1
        time.sleep(0.1)
    chars = sum(len(t) for t in texts)
    print("kept", kept, "skipped", skipped, "chars", chars)
    if not texts or chars < 1000:
        print("no DraCor dialogue downloaded", file=sys.stderr)
        sys.exit(1)
    tmp = out_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n\n".join(texts))
    os.replace(tmp, out_path)


if __name__ == "__main__":
    main()
