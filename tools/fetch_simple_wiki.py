#!/usr/bin/env python3
"""Download plain-English article intros from Simple English Wikipedia.

Simple English Wikipedia (CC BY-SA 4.0) writes short sentences with common
words. The intros of the Basic English 850 word list and of a curated set of
everyday, feeling, science, nature, society and technology topics add clear,
simple sentences to the training text: the kind of English a reply should use.

Usage:
  python3 tools/fetch_simple_wiki.py corpus/simple_wiki.txt [--limit N]
"""
import json
import sys
import time
import urllib.parse
import urllib.request

API = "https://simple.wikipedia.org/w/api.php"
UA = {"User-Agent": "IRIS-lexicon/1.0 (Kiba Labs; open corpus builder)"}

# Curated topics: feelings and mind, body and health, home and food, nature,
# science, technology, society, arts and the world.
TOPICS = [
    "Emotion", "Feeling", "Love", "Fear", "Anger", "Happiness", "Sadness", "Joy",
    "Hope", "Grief", "Trust", "Courage", "Kindness", "Friendship", "Family",
    "Hate", "Surprise", "Disgust", "Shame", "Guilt", "Loneliness", "Stress",
    "Mind", "Brain", "Memory", "Thought", "Dream", "Sleep", "Consciousness",
    "Imagination", "Learning", "Language", "Word", "Music", "Art", "Story",
    "Book", "Film", "Dance", "Painting", "Poetry", "Theatre", "Game", "Sport",
    "Body", "Heart", "Blood", "Brain", "Skin", "Eye", "Hand", "Health", "Doctor",
    "Medicine", "Disease", "Pain", "Food", "Water", "Bread", "Milk", "Fruit",
    "Apple", "Rice", "Tea", "Coffee", "Kitchen", "House", "Home", "Room",
    "Window", "Door", "Garden", "School", "Teacher", "Student", "Library",
    "Work", "Money", "Bank", "Market", "Shop", "City", "Town", "Village",
    "Street", "Road", "Car", "Train", "Ship", "Boat", "Airplane", "Bicycle",
    "Travel", "Holiday", "Weather", "Rain", "Snow", "Storm", "Wind", "Cloud",
    "Sun", "Moon", "Star", "Sky", "Sea", "Ocean", "Whale", "Fish", "Bird",
    "Dog", "Cat", "Horse", "Animal", "Plant", "Tree", "Flower", "Forest",
    "Mountain", "River", "Lake", "Island", "Desert", "Fire", "Earth", "Nature",
    "Light", "Color", "Sound", "Heat", "Cold", "Time", "Space", "Universe",
    "Gravity", "Energy", "Electricity", "Magnet", "Atom", "Chemistry", "Physics",
    "Biology", "Science", "Mathematics", "Number", "Computer", "Internet",
    "Telephone", "Radio", "Television", "Robot", "Machine", "Engine", "Metal",
    "Plastic", "Glass", "Paper", "Wood", "Stone", "Bridge", "Building",
    "Religion", "History", "War", "Peace", "Law", "Government", "Country",
    "People", "Child", "Woman", "Man", "Human", "Society", "Culture", "Freedom",
    "Power", "Truth", "Justice", "Idea", "Problem", "Question", "Answer",
]


def get(params):
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(7):
        req = urllib.request.Request(url, headers=UA)
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except Exception:
            if attempt == 6:
                raise
            time.sleep(4.0 * (attempt + 1) * (attempt + 1) / 2)
    raise RuntimeError("unreachable")


def arg_value(argv, flag, default):
    if flag in argv:
        return int(argv[argv.index(flag) + 1])
    return default


def main() -> None:
    argv = sys.argv[1:]
    out_path = "corpus/simple_wiki.txt"
    if argv and not argv[0].startswith("--"):
        out_path = argv[0]
    limit = arg_value(argv, "--limit", 400)

    # The curated topics come first (richer intros, including feelings and
    # emotions), then the Basic English 850 word list fills the rest.
    titles = []
    seen = set()

    def add(title):
        t = title.strip()
        if not t or t in seen:
            return
        seen.add(t)
        titles.append(t)

    for t in TOPICS:
        add(t)
    cont = None
    while len(titles) < 900:
        params = {"action": "query", "format": "json", "list": "categorymembers",
                  "cmtitle": "Category:Basic English 850 words", "cmlimit": "500",
                  "cmnamespace": "0"}
        if cont:
            params["cmcontinue"] = cont
        try:
            d = get(params)
        except Exception as e:
            print("skip category", e)
            break
        for m in d.get("query", {}).get("categorymembers", []):
            add(m.get("title", ""))
        cont = d.get("continue", {}).get("cmcontinue")
        if not cont:
            break
    titles = [t for t in titles if len(t) > 1 and t[:1].isalpha()][:limit]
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
        time.sleep(1.0)
        for page in d.get("query", {}).get("pages", {}).values():
            text = (page.get("extract") or "").strip()
            if len(text) < 80:
                continue
            low = text.lower()
            if ("may refer to" in low or "might mean" in low or "can mean" in low
                    or "may mean" in low or "disambiguation" in low):
                continue
            paragraphs.append(text)

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(paragraphs))
    print("articles", len(paragraphs), "chars", sum(len(p) for p in paragraphs))


if __name__ == "__main__":
    main()
