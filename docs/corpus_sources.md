# Corpus sources for training

I.R.I.S. learns its words, sentences and facts from open text. This page lists
the sources that are pulled into `corpus/` today, and the sources that were
researched and held back, with the reason. `corpus/` is not committed; the
files are downloaded on the first boot or by the scripts under `tools/`.

## Sources pulled today

| Source | What it adds | Licence | How it is pulled |
|---|---|---|---|
| Project Gutenberg ebooks (17 titles) | Narrative grammar, dialogue and science. Includes Charles Darwin, *The Expression of the Emotions in Man and Animals* (#1227) and *On the Origin of Species* (#1228), *The Adventures of Tom Sawyer* (#74), *Treasure Island* (#120), *The Wonderful Wizard of Oz* (#55), *A Christmas Carol* (#46), *The Secret Garden* (#17396), *The Call of the Wild* (#215), *The War of the Worlds* (#36), *The Importance of Being Earnest* (#844) and *Adventures of Huckleberry Finn* (#76), beside *Moby-Dick* (#2701) and the five earlier books. | Public domain in the United States (Project Gutenberg permission page: <https://www.gutenberg.org/policy/permission.html>). | `src/corpus_boot.cpp` downloads `https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt` with `curl` when a file is missing. |
| Wikipedia most-read article intros | Current words and names; leads the vocabulary counts. 400 most-read articles of the latest day (494 intros when last pulled). | CC BY-SA 4.0. | `tools/fetch_modern_corpus.py` (Wikimedia pageviews top endpoint, days relative to today, plus the extracts API) → `corpus/modern.txt`. |
| Simple English Wikipedia intros | Short, plain sentences with common words, including feelings (emotion, love, fear, joy, grief) and everyday topics. 351 articles: a curated topic list plus the Basic English 850 word list. | CC BY-SA 4.0. | `tools/fetch_simple_wiki.py` (MediaWiki API) → `corpus/simple_wiki.txt`. |
| DraCor American Drama Corpus (40 plays) | Spoken dialogue without stage directions or speaker names. 26,200 sentences and 372,223 words enter the training text. | CC0 1.0 (checked on each play's TEI before download). | `tools/fetch_dracor.py` (DraCor API `/spoken-text`, with a licence check on `/tei`) → `corpus/dracor_am.txt`. |

## How the text is used

- The files are read in this order: modern Wikipedia, Simple English
  Wikipedia, DraCor American Drama dialogue, *Moby-Dick*, then the extra
  Gutenberg books.
- Only sentences of 6 to 60 words are kept. Boilerplate, license text and
  disambiguation lines are dropped. The total budget is 1,800,000 words
  (`kDefaultMaxTokens` in `src/corpus_boot.h`), which fits every source pulled
  today.
- The boot log prints one `corpus: <name> — <n> sentences, <n> words` line per
  source, and the total (91,961 sentences, 1,701,598 words when last pulled).
- A file counts only when it holds real text. A missing or empty file is
  downloaded again; a failed download is removed so the next boot retries, and
  the built-in seed for that source stands in, so the modern words never drop
  out. Script output is saved in `corpus/fetch_modern.log` and
  `corpus/fetch_simple.log` and `corpus/fetch_dracor.log`.
- The language model's saved file (`model/palm.bin`) carries its own 4,096-word
  vocabulary. New sources enrich the semantic web and the training stream at
  once; words outside the saved vocabulary become `<unk>` for the decoder until
  a model is trained from an empty `model/palm.bin`.

## Researched, not pulled yet

| Source | Why it is a good fit | Licence | Why it is held back |
|---|---|---|---|
| Gutenberg Dialogue Dataset (EACL 2021, <https://aclanthology.org/2021.eacl-main.11/>) | 14.8M English dialogue utterances extracted from Project Gutenberg books. | Built from public-domain Project Gutenberg books. | Large download; our own Gutenberg books already give narrative and dialogue. |
| Other DraCor corpora (<https://dracor.org/doc/corpora>) | Plays in TEI/XML and plain text through an API, dialogue-heavy. | Mixed: EngDraCor and Shakespeare are CC BY-NC, GerDraCor is CC0 but German. | American Drama Corpus (CC0) is pulled; non-English and non-commercial corpora are held back. |
| Library of Congress Selected Digitized Books (<https://data.labs.loc.gov/digitized-books/README.html>) | About 90,000 public-domain books, bulk data. | Public domain. | Very large; needs a bulk download and extraction step. |
| Common Corpus and English-PD (PleIAs, Hugging Face) | Trillions of open-licensed and public-domain tokens; English-PD has about 736,000 books. | Open licences and public domain per dataset card. | Needs the Hugging Face datasets loader and a size cut to fit this machine. |
| OpenStax textbooks (<https://openstax.org>) | Clear science and maths prose. | CC BY-NC-SA 4.0 (changed from a mix with CC BY in 2026); non-commercial. | Non-commercial licence; skipped to keep the corpus open for commercial use. |
| DailyDialog | Short everyday conversations with emotion labels. | CC BY-NC-SA 4.0; non-commercial. | Non-commercial licence; skipped. |
| ConvoKit Wikipedia Talk Pages (<https://convokit.cornell.edu/datasets.html>) | Real conversations between editors. | Terms must be checked per dataset. | Licence and terms not verified yet. |
| Enhanced Shakespearean Corpus | Historical dialogue. | CC BY-NC-SA; extra terms apply. | Non-commercial; skipped. |
