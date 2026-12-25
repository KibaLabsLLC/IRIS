
<img width="1536" height="1024" alt="Minimalist Geometric Iris Logo" src="https://github.com/user-attachments/assets/a701e939-ecba-4f46-8460-7b9bbf4df855" />

# I.R.I.S

**Intelligent Reasoning Integration System** — by **Kiba Labs, LLC**

I.R.I.S is a cognitive engine with a language core of its own. It reads English,
reasons over the meaning of words — grounded on a semantic plane — keeps a
context window of what was just said, and answers in English in sentences of its
own. It learns the words people use.

This repository used to be Synaptic, an experiment whose language was Toki Pona.
The language system has been replaced: I.R.I.S speaks English, and its words are
chosen from meaning rather than from a fixed constructed vocabulary.

---

## The language core

The language system lives in [`src/iris_language.h`](src/iris_language.h) and
[`src/iris_language.cpp`](src/iris_language.cpp). It carries no stored reply and
no seed dialogue: each word comes from the corpus, the brain and the self web.
A word is chosen by the meaning it is grounded to and by the words that tend to
follow the context.

A reply opens on the subject of the prompt, and a second sentence is kept only
when it stays on that subject.

### 1. A semantic vector and its plane

Every word carries a **2048-dimensional semantic vector** (`SEM_DIM = 2048`).
It is not its spelling and it is not typed in by hand: it is learned from the
words this word has been seen next to.

- the co-occurrence counts of a word are weighted with **PPMI** (positive
  pointwise mutual information), so frequent but meaningless pairs do not count,
- those weights are folded into 2048 dimensions with **random indexing**, a
  sparse random projection that keeps a few ±1 entries per context feature;
  this is how the space can still be built from a few hundred words,
- the vectors are unit-normalised, so two words can be compared with a cosine.

The space is then flattened onto its **principal 2-D plane**, found with power
iteration on the vector covariance. Every word is **grounded to a nearby place on
that plane**: the plane component of its vector, keeping a 10% residual so the
full 2048 dimensions still count. Words are placed beside each other by meaning,
not by spelling:

| pair | plane distance |
|------|----------------|
| `warm` / `joy` | 0.07 |
| `warm` / `love` | 0.14 |
| `warm` / `kind` | 0.15 |
| `warm` / `war` | 1.40 |
| `warm` / `cold` | 1.57 |

A word that is new to I.R.I.S is placed on the plane before it is used: the
plane point of a word is seeded from the host system's embedding (the *grounder*
hook set in `main.cpp`), then corrected by its context as soon as it has been
seen next to other words.

When the system is about to speak, it builds a **target vector** from the words
in its context window and from its own state (valence, arousal, φ, attention).
Plausible words are then ranked by how near they are to that target, how likely
they are to follow the context, and how much they belong to the prompt.

### 2. Context-window probability

Every word also carries the statistics of which words appear next to it, inside a
rolling window of the last few words. For each position I.R.I.S estimates

```
P(next | context) = 0.62 · P(next | last two words)
                  + 0.30 · P(next | last word)
                  + 0.08 · P(next)
```

with backoff from the longer history to the shorter one. The chosen word is the
candidate with the best combined score:

```
score = 0.42 · P(next | context)
      + 0.22 · proximity(candidate, target)
      + 0.08 · cosine(candidate, target)
      + 0.14 · association with the words of the prompt
      + 0.06 · how much the word is used at all
```

The first word of a reply also leans on where the prompt lives on the plane.
A word with no occurrence after the current context is only allowed in when its
meaning is very close to the target, which keeps a long sentence grammatical
instead of dissolving into loosely related words.

### Generating a sentence

**The answer names the subject of the question.** The input is read for the
word the question is about: `What is a computer?` asks about *computer*,
`How does the internet work?` about *internet*, `Who wrote Hamlet?` about
*Hamlet*. The first word of the reply is that subject, and it earns `1.60`
there. If the subject is not in the candidate pool, it is placed into the pool
from its own meaning and its own counts. Every other word still comes from the
search, so the reply stays on the subject instead of circling it.

A content word that sits far from the subject loses `0.30`, a content word
that never met the subject in the corpus loses `0.18` more, and a reply that
never comes near the subject loses `0.35` of its quality, so it is not the
attempt that is kept.

There are no stored replies and no courtesy table. The seed dialogue is gone,
so no reply can fall back on a phrase such as "a word that keeps its place" or
"I am glad to help": every word comes from the corpus, from the brain and from
the web. Third glue word in a row loses `0.35`, and a path may end only after
ten words, so a reply has to say something instead of trailing off.

For each position the language ranks every word in reach with:

- `0.46` how well it follows the word before it (the trigram, then the bigram,
  interpolated with the bigram and the unigram counts),
- `0.26` how near it sits to the aim on the semantic plane,
- `0.06` the angle to the aim in the full semantic space,
- `0.10` association with the prompt,
- `0.05` how often the language uses the word at all,
- `0.10` to `0.24` the RNN brain's next-token score (set by phi),
- `0.55` when the word answers an input word still open.

A word that never followed the last one loses `0.30`, unless it is the first
word. A word of the prompt earns `0.22`. A three-word phrase used in the last
replies loses `0.55`, so the search leaves the most likely rut. The substrate
adds a little noise to the branches (arousal, curiosity, doubt, phi), so two
searches do not walk the same path.

Each reply is generated **two or three times** and the attempt that reads best
is kept. An attempt is scored by its length, variety, content, how many input
words it answered, and its flow (how well each word follows the word before it).

For each position the language ranks every word in reach with:

- `0.50` how well it follows the word before it (the trigram, then the bigram),
- `0.20` how near it sits to the aim on the semantic plane,
- `0.06` the angle to the aim in the full semantic space,
- `0.10` association with the prompt,
- `0.05` how often the language uses the word at all,
- `0.10` to `0.24` the RNN brain's next-token score (set by phi),
- `0.32` when the word answers an input word still open.

A word that never followed the last one loses `0.30`, unless it is the first
word. The best words are sampled from a softmax whose width comes from the
substrate (arousal, curiosity, doubt, phi), so the reply is not deterministic.

Each reply is generated **three to six times** and the attempt that reads best
is kept. An attempt is scored by its length, variety, content, how many input
words it answered, and its flow (how well each word follows the word before it).

### Answering every word of the input

Every content word of the input is a **target**. A target is answered when the
reply uses it, or a word learned beside it. Each position gives a bonus to a
word that answers a target still open, so the reply moves through what was
asked.

The plan line reports the result, for example `answered 6 of 8 input words`.
Function words (`the`, `is`, `you`) carry the grammar and need no answer of
their own.

The paths are pruned, not sampled from a softmax, so I.R.I.S is close to
deterministic for a given state. Two decoders are kept for measurement:
`IRIS_DECODER=sample` draws one word at a time from the same scores, and
`IRIS_NO_TOPIC=1` turns the subject rule off. Measured over 30 prompts and
three samples each, the search and the draw are level: the difference in
prompt-word share is `+0.005` (95% CI `-0.016` to `+0.028`) and the difference
in quality is `-0.029` (95% CI `-0.064` to `+0.005`). The draw is about four
times faster per reply (`0.26 s` against `0.93 s`). A small grammar gate stops two determiners in
a row, a sentence that opens on a preposition or a conjunction, a repeated
three-word phrase, and a possessive of a name (`espn's`). The end of a sentence is read
from the corpus, not from a pattern.
question.

### The size of the lexicon

The core seeds **15,350 words** at boot. That is about fifteen times the 1,011
words it carried before. The words come from two corpora of long sentences:

- **3,604 modern sentences** (76k words) from the opening text of the
  most-read Wikipedia articles of several recent days, in
  `src/seed_modern.cpp`,
- **2,359 sentences** (53k words) from a public-domain book (Herman Melville,
  *Moby-Dick*, Project Gutenberg ebook 2701), in `src/seed_book.cpp`.

Each sentence teaches its words, the words beside them and the word that
follows, so the words arrive with context and not as a bare list. The modern
corpus is read first, so today's words lead the counts and the older words
only add size. Both corpora share one budget of distinct words: the modern
corpus replaces old vocabulary instead of growing the lexicon. Sentences with
old forms (`thee`, `hath`, `unto`) are dropped.

`tools/fetch_modern_corpus.py` downloads the modern text.
`tools/make_seed_book.py BOOK MODERN src` rebuilds both source files inside
the shared budget.

A library that size changes the cost of a turn, so the core works in one pass:

- the first build grounds every word, about five seconds, once per start,
- a later turn grounds only the words that just arrived,
- a word the book used once waits for more context before it is spoken,
- the brain scores every candidate from one cached forward pass,
  so the graph is read once per word of the reply,
- only the words the user taught are written to `state.dat`; the seed words
  come back at boot.

### Learning new words

Every input is learned before it is answered:

- unknown words join the lexicon, grounded from the context they arrived in,
- bigram and trigram counts are updated from the words around them,
- `X means Y` is recorded as a definition, so `what is X` can be answered later,
- words of a reply are associated with the words of the prompt that produced it.

The completed exchange is linked so the next prompt continues the conversation.
I.R.I.S does **not** learn its own wording: a model that echoes itself only ever
says one thing.

At boot the corpus also fills the host embedding and bigram tables: the 1,024
most frequent words get a 1,024-dim PPMI co-occurrence embedding, and the 30,000
most frequent adjacent pairs fill the bigram table. The reply path used to leave
these tables empty (the saved state said `0 embeddings, 0 bigrams`). Each turn
now adds up to 12 new word embeddings and teaches the bigrams of the prompt and
the reply.

### One speaker at a time

The screen loop and the HTTP handler both drive the language core. Every public
entry point (`respond`, `speak`, `observe`, `rehearse`, `save`, `load`, the
hooks) takes one recursive lock, so a reply is never built while the observer
replaces the self state under it. This is what keeps a long reply whole when a
request arrives while the screen is ticking.

The learned language is saved with the rest of the state in `state.dat` and
loaded on the next start.

---

## The PaLM decoder, the semantic web and the reasoning loop

The reply now comes from three new modules: a small PaLM-style decoder
(`src/palm.{h,cpp}`), a typed semantic web with a rule engine
(`src/semantic_web.{h,cpp}`), and the cognitive cycle that joins them to the
substrate (`src/palm_bridge.{h,cpp}`). The old composer stays as the fallback
when the decoder is not ready.

**The decoder.** Dense, decoder-only transformer: one pre-LayerNorm, attention
and SwiGLU MLP in parallel on the same normalised input, RoPE, causal mask,
no biases, tied input/output embeddings, logits scaled by `1/sqrt(d_model)`.
Configuration: 3 layers, `d_model` 96, 4 heads, `d_ff` 384, context 64,
4,096-token word vocabulary (lower case, punctuation split), 835,968
parameters. Tokens are words, so every token is also a node of the web.
AdamW, gradient clipping, hand-written backward pass, OpenMP on the rows.

**Training.** The first boot trains for 90 s and saves `model/palm.bin`. A
background thread then trains 40 s and saves, every 45 s, so the model keeps
improving while the engine runs. Later boots load the file and start at once.
The learning rate falls with the total step count
(`0.003 / (1 + steps / 50000)`, floor 0.0003), and every training call saves a
checkpoint every 30 s. Measured on this machine (native build, about 65
steps/s): the first 150 s gave 8,552 steps and loss 5.69; the long training
runs then reached 328,933 steps and 7.15M tokens — about 14 passes over the
[then 500k-token](docs/corpus_sources.md) corpus. On 300 fixed corpus sentences (5,409 tokens), the mean
cross-entropy fell from 5.13 (ppl 169) at 31.5k steps to 4.18 (ppl 65) at 327k
steps.

**The semantic web.** 28,065 nodes, 21,313 edges and 3,060 triples built from
the corpus in about half a second: 2,769 `near` links, 216 `is-a`, 2 `part-of`,
40 `antonym` seeds (258 solid facts). Edge types: `next`, `near` (PPMI), `is-a`,
`part-of`, `cause`, `antonym`, and `svo`. It offers personalised PageRank
(`spread`), relation tokens (`is-a:animal`), a rule engine (`prove`: symmetry
for `near`/`antonym`, transitive chains for `is-a`/`part-of`/`cause` up to 3
hops), `derive` (facts the prompt implies), `deriveTree` (depth-3 tree search
over derived claims: each node is a claim, a step the rule engine cannot prove
or that repeats a word is pruned, depth capped at 3), `contradicts` (negated
`is-a` and antonym claims), `ground` (a deterministic grounded vector) and
vector-symbolic binding (`bind`, `bundle`, `unbind`, `encodeTriple` with
SUBJ / REL / OBJ roles). With the dialogue corpus (91,961 sentences,
1,701,598 words) the web has 44,569 nodes, 50,255 edges and 9,223 triples.

Extraction is strict. Facts come only from clear patterns (`X is a Y` when
both sides are noun-like and the phrase ends there, `X is a kind of Y`,
`Y such as X`, `X is part of Y`, `X causes Y`, `X leads to Y`, `X is the
opposite of Y`). The loose `the X of the Y` part-of rule and the `makes` /
`brings` cause rules are gone. Modifier words (adjectives, nationality words,
participles, adverbs, numbers) are rejected on both sides. Each first sighting
gets a pattern confidence of 0.63 to 0.95; every repeat sighting adds 0.05 (up
to 0.99). Only facts with confidence at least 0.60 are used by `prove`,
`derive`, `relationTokens`, `lookup`, `snapshot` and the reply loop; `near`
links are similarity, not facts. Every triple carries a confidence and a
source (`corpus`, `seed` or `user`).

**One turn.** Prompt words are seeds. Spreading activation, relations of those
words and derived facts become a bonus map (kept light, so the decoder leads).
Only solid facts (confidence at least 0.60) reach this map.
**Relation tokens in the context window:** the top solid triples of the prompt
entities (at most 4, ranked by how many prompt words touch the same triple)
are written as context words before the subject, e.g. `kind money man` for
`man is-a money` and `kind animal kind pet cat` for `cat`. Each relation has a
one-word label the vocabulary knows (`is-a` → `kind`, `part-of` → `part`,
`cause` → `cause`, `antonym` → `opposite`). With no in-vocabulary triple the
context is just the subject word, as before.
**Depth-3 tree search:** for a `why`, `how` or `compare` question the web runs
`deriveTree` from the seeds. Each node is a derived claim `(subject, relation,
object)`; a step is kept only when the rule engine proves the solid edge and
the word is not already on the path; depth is capped at 3 and 12 claims are
kept. The chains are reported in `/api/chat` (`tree`) and their new words,
deeper claims weighted less, join the derived facts.
The reply opens on the prompt's subject word, the first seed the vocabulary
knows, and the decoder continues from that word the way it continues a corpus
sentence. It draws 3 to 6 attempts of up to 12 more tokens each, with the logits biased by: web evidence (modest, scaled by `phi`), a bonus for unused prompt words (strongest at the start), a small flow bonus (0.6) for words that follow the last word in the web through a link of weight at least 0.25, a penalty for repeated content words, the coherence guard described below, and the workspace anchors and open goal from the substrate. For a definition question the linking verbs get a push of 4.0 logits right after the subject and a higher score weight (0.08). Curiosity, arousal and certainty set the temperature; the substrate
sets the number of attempts. A reply is valid when it names a prompt word,
passes the grammar gate (at least one verb, no doubled determiners, no content
word three times) and the rule-engine contradiction check; for a definition
question (`what is ...`) the second word must be a linking verb (`Cat is ...`). The best-scoring attempt is kept: grammar (0.23) and coherence (0.24) lead, then web grounding (0.17), prompt coverage (0.16), decoder confidence (0.06), derived facts (0.02), opening on the subject (0.02), a linking verb after the subject (0.05 for definitions, 0.02 otherwise) and a planned-sentence credit (0.05); each word past 8 costs 0.015, and each contradiction costs 0.40. Decoder confidence is small because the model is small; a clean, grounded, short sentence beats fluent word soup. For a definition question, `tell`, `why`, `how` and `compare` prompts the loop also builds two planned frames and scores them with the same function: a provable `is-a` claim (`Whale is a fish.`, `Cat is domestic.`) and a grounded evidence frame (`Sky is blue.`, `Dog is a mammal.`); a drawn attempt can still win. A clipped ending (`s`, `t`, `d`) never follows a determiner and never passes the gate, so `the's` cannot appear. Clean-up joins clipped endings (`it s` → `it's`), writes `i` as `I`, fixes `a` to `an` before a vowel sound, and drops hanging glue words at the end. If the subject word is not in the vocabulary, the decoder starts freely from the known question words. The reply effect flows back through `cognition::commit` as before.

**Coherence.** The research on local coherence says that a text holds together when its entities form a connected chain (the entity grid and entity-graph models; Barzilay & Lapata 2008, Guinaudeau & Strube 2013, `Cohere` 2016) and that knowledge-graph text planning enforces coherence by keeping each sentence on a subgraph of related entities (CETP, SIGIR 2021; Structure-aware KG-to-text, EMNLP 2023). Decoding papers add that tiny models drift because their token distribution alone is a poor sentence objective, and that an explicit constraint at each step (a plausibility or repetition constraint; contrastive decoding, ACL 2023; distributional constraints, ACL 2018) fixes the drift. I.R.I.S embodies this in four places:

- **Coherence metric.** For every attempt the loop walks the content words (glue words and punctuation are skipped; relation labels count as content). A content word counts when it is in the topic (prompt, derived facts, or web evidence in the grounded set: weight at least 0.15, at most the 12 strongest words) or when it is a direct web neighbour (`neighbours`, any relation, weight at least 0.25) of a prompt/derived word or of a grounded core word; there is no multi-hop chain. The share that passes is `coherence` (`palm.coherence` in `/api/chat`). To keep a larger corpus from flooding the loop, evidence uses only spread mass ≥ 0.03 (scaled 0.6), neighbours of weight ≥ 0.25 (scaled 0.30; a weaker link is never used), relation-token targets (0.20), derived words (0.25) and tree claims (0.22 at depth 1, −0.04 per hop), summed per word before the threshold.
- **Drift guard at each step.** `Tuning.coherenceHard` is true by default: while drawing, a content word that is neither in the topic nor directly linked (weight ≥ 0.25) to a prompt/derived core word is never drawn. The older logit-penalty path remains for `reply_bench --hard 0` (6.0 by default; tuned earlier: 1.0 gave coherence 0.440, 2.2 gave 0.568, 2.6 gave 0.657 but link_second fell to 0.857). The guard uses the same rule as the coherence metric, so 1.000 means every content word of every fixed-bench reply is in the topic or a direct web neighbour of it; it is not a human judgement of meaning.
- **One clause, then stop.** Attempts are capped at 10 new tokens; words past 8 cost 0.015 in the score; K is 3–6 attempts and, if none passes the gate, up to 10 more with the sampler opened.
- **Grounded plans and grammar.** A definition question (also `tell`, `why`, `how`, `compare`) tries planned frames from a provable `is-a` fact (`X is a/an Y.`, `Cat is domestic.`) and from a grounded neighbour (`Sky is blue.`); `trace` reports `plan` and `(kept)`. The grammar gate rejects a clipped ending after a determiner, a determiner that takes no noun (`the how`), wrong `a`/`an`, a mass noun after `a`/`an` (`a money`), `a`/`an` + plural (`a videos`), `is`/`was` + plural, `are been`, number agreement errors, a dangling end (`... the.`) and a content word three times; a determiner + adjective with no noun after it (`a domestic.`) lowers the grammar score. The definition push is 4.0 logits.

Measured before and after the coherence change on the same model (352,486-step snapshot, 24 prompts, 3 runs each):

| metric | before | after | delta |
|---|---|---|---|
| coverage | 0.882 | 0.926 | +0.044 |
| valid | 1.000 | 1.000 | +0.000 |
| subject_first | 0.958 | 0.958 | +0.000 |
| link_second | 0.762 | 0.952 | +0.190 |
| length | 10.15 | 11.38 | +1.22 |
| lp | 0.735 | 0.730 | -0.004 |
| grounding | 0.311 | 0.465 | +0.154 |
| coherence | 0.314 | 0.568 | +0.254 |
| quality | 0.747 | 0.780 | +0.032 |

The score formula changed in the same step (coherence and the length penalty are now terms of it), so `quality` before and after is not a like-for-like number; the other rows are direct measurements. Replies went from "Whale is a very serious one that is not the most interesting part of the world." to "Whale is a very kind of this fish." and from "Man is a very serious one of the most interesting people." to "Man is to be so for in the matter with his will I."

**All tokens preloaded and scanned.** Before the first reply, every word token of the decoder (4,091 tokens; the five special tags stay out) is loaded into the semantic web (`Web::preload`, adding any missing node) and grounded on the Perlin island (`World::preload`, one home per token). The web already held all 4,091 words from the corpus, so that step adds 0 nodes there; the headspace now holds all 4,091 homes and refreshes them if the terrain is raised, lowered or re-seeded. On each reply one scan walks all 4,096 vocabulary slots at once and records for each token: its web node, whether it is in the topic (prompt, derived facts, grounded set) or a web neighbour of a topic word, its evidence weight, whether it has a headspace home and its terrain height. Tokens grounded by both the web and the island get a light start bonus (`biasScale × 0.35 × linkWeight`), and the chosen reply tokens are grounded in the headspace as before. The trace reports the counts, e.g. `scan 4096/web 64/home 4091`; `/api/chat` still returns the grounded trail.

**Unlikelihood and decoding fixes.** `src/palm.cpp` now has an unlikelihood term (Welleck et al. 2020) in the training gradient: prior content tokens in the context (glue words skipped, at most 8, newest first) get `−α·log(1 − p_c)`, with weight `α` set by `palm_retrain --unlikelihood`. Warm-start runs from the dialogue model (120 s each, learning rate 0.001 → 0.0002, about 9,500 steps) on the fixed bench with coherence penalty 6.0:

| α | steps | coherence | grounding | lp | quality |
|---:|---:|---:|---:|---:|---:|
| none (base model) | 390,173 | 1.000 | 0.637 | 0.746 | 0.866 |
| 0 (control) | 399,702 | 1.000 | 0.586 | 0.750 | 0.861 |
| 0.25 | 399,880 | 1.000 | 0.547 | 0.756 | 0.858 |
| 0.5 | 399,436 | 0.995 | 0.536 | 0.758 | 0.856 |
| 1.0 | 399,842 | 1.000 | 0.533 | 0.762 | 0.855 |

Unlikelihood raised decoder confidence (`lp` 0.750 → 0.762 over the control) and kept coverage at 1.000 at α = 0.5, but it lowered grounding and quality slightly, so the base model stays installed. With the current reply loop (§12 of `docs/palm_design.md`) the same base model scores coherence 1.000, grounding 0.898, quality 0.875, coverage 0.949 and length 5.38 on the fixed bench; the 0.866 quality row above used the earlier scoring formula. Decoding knobs live in `palm_bridge.h` (`Tuning`) and `reply_bench` flags `--coh`, `--hard`, `--glue`, `--fourgram`, `--lookback`, `--lb-threshold`: on the same model, a four-gram penalty of 8.0 with glue repeat 2.0 gave coherence 0.913 and quality 0.843 against the default 0.816 / 0.833 (before the guard raise); the simplified look-back drift penalty (0.5) was worse (coherence 0.833, lp 0.538) and stays off; the four-gram penalty stays at its 4.0 default.

**Substrate.** The global workspace supplies anchors, the goal pulls its words, `phi` sets the strength of the whole bias, qualia closes the temperature, and the rule engine is the verifier. `POST /api/chat` now also returns `"palm": {vocab, params, loss, steps, attempts, quality, valid, lp, coverage, grounding, coherence, violations, web_nodes, web_edges, web_triples, derived, relation_tokens, tree_search, tree, trace}` and `"headspace": {...}` with the grounded tokens.

Examples from `/api/chat` with the trained model (eval loss 4.18):

```
Q: what is a whale?              A: Whale is a very kind of this fish.
Q: what is a dog?                A: Dog is an american television series of the year in the united states.
Q: how does the internet work?   A: Internet and with the work of the whale on the pequod was.
Q: why does a man want money?    A: Man you are not so money for it is of a matter.
Q: compare a father and a whale  A: Father is a whale or a man of that is not so than.
```

The replies now read as English clauses and use the prompt's words. They are
still not true answers: the corpus has no question-answer pairs, the model has
835,968 parameters, and many corpus words still fall outside the 4096-word
table. The background trainer keeps going, and every save is a better model.

**Retraining on the expanded corpus.** When the corpus grew from 500k to
1.33M words, 869 new words entered the top-4096 table (the old table's unknown
rate on the new corpus was 13.17%; the new table's is 10.91%).
`tools/vocab_remap.cpp` rebuilds the table from the boot sentences, keeps the
trained rows of the 3,227 shared words and all hidden layers, and starts each
new word row from the trained rows of the words it keeps company with in the
corpus, scaled to the mean row norm (5.51). `tools/palm_retrain.cpp` then
trains on the corpus for a time budget and keeps `<unk>` tokens in the
sentences as `palm.cpp` does. On the remapped file, 37,479 steps at learning
rate 0.0012 in 600 s (62.5 steps/s) brought the sampled loss to 4.70; a
200-sentence check (4,120 tokens) reads 4.57 NLL on sentences without unknown
words and 5.24 on sentences that hold one. The saved decoder has 567,183
steps, loss 4.747 and 4,096 words. Build the two tools like `reply_bench` and
run `/tmp/vocab_remap --in model/palm.bin --out /tmp/palm_remap.bin`, then
`/tmp/palm_retrain --model /tmp/palm_remap.bin --out model/palm.bin --seconds
600 --lr 0.0012`.

**Measuring replies.** `tools/reply_prompts.txt` holds 24 fixed test prompts
and `tools/reply_bench.cpp` answers each one 3 times with fixed seeds, a fixed
cognitive field and the current model. It prints one line per prompt and these
means over all runs: prompt `coverage` (share of prompt words in the reply),
`valid` (the kept attempt passed the grammar gate and the rules),
`subject_first` (the reply opens on a prompt word), `link_second` (for the 14
definition prompts, a linking verb right after the subject), reply `length` in
words, decoder confidence `lp`, web `grounding`, and the bridge `quality`
score. Because the seed is fixed, the same model gives the same numbers.

```
# record the baseline (already saved as tools/reply_bench_baseline.txt)
/tmp/reply_bench --save tools/reply_bench_baseline.txt
# after a change: rebuild, then see the numbers before and after
/tmp/reply_bench --compare tools/reply_bench_baseline.txt
```

The baseline in `tools/reply_bench_baseline.txt` is now the new loop (preload, all-token scan, coherence penalty 6.0) on the dialogue model (390,173 steps): coverage 0.991, valid 1.000, subject_first 1.000, link_second 1.000, length 11.93, lp 0.746, grounding 0.637, coherence 1.000, quality 0.866. The earlier baseline (retrained decoder, 567,183 steps, new 4,096-word table, tightened evidence) was coverage 0.965, valid 1.000, subject_first 0.986, link_second 1.000, length 11.79, lp 0.733, grounding 0.493, coherence 0.807, quality 0.817. After DraCor dialogue was added, a warm-start retrain on the expanded corpus (386,275 steps) gave coverage 0.984, valid 1.000, subject_first 1.000, link_second 1.000, length 11.15, lp 0.747, grounding 0.506, coherence 0.879, quality 0.837 with the old loop (penalty 3.0, no preload scan). The previous baseline, on the 352,486-step snapshot with the old table and the 500k corpus, was coverage 0.926, valid 1.000, subject_first 0.958, link_second 0.952, length 11.38, lp 0.730, grounding 0.465, coherence 0.568, quality 0.780. The expanded corpus with that old snapshot gave coverage 0.935, link_second 0.976, lp 0.724, grounding 0.454, coherence 0.552, quality 0.777; the retrain and the tighter evidence together give the new row. `--compare` prints the delta for each mean and lists every prompt whose coverage, validity, linking verb, coherence or quality changed. A baseline file without a `coherence` column still compares the older metrics and prints `n/a` for coherence. `--model FILE` and `--runs N` are also supported. Stop the app (or point `--model` at a fixed copy) before comparing loop changes: the background trainer changes `model/palm.bin`, and the comparison notes when the step count differs.

Measured before and after the relation-token / tree-search change, on the same
model (352,486 steps), 24 prompts, 3 runs each:

| metric | before | after | delta |
|---|---|---|---|
| coverage | 0.877 | 0.882 | +0.005 |
| valid | 0.986 | 1.000 | +0.014 |
| subject_first | 0.958 | 0.958 | 0.000 |
| link_second | 0.476 | 0.762 | +0.286 |
| length | 10.63 | 10.15 | -0.47 |
| lp | 0.745 | 0.734 | -0.011 |
| grounding | 0.284 | 0.311 | +0.026 |
| quality | 0.730 | 0.747 | +0.018 |

The first relation-token version used the two-word `is a` label; it scored
quality 0.719 and link_second 0.405. The one-word label (`kind`) plus the
linking-verb push raised both; the push alone gives link_second 0.667 and
quality 0.749. The tree search changed only the `compare a father and a whale`
prompt on this set (quality 0.720 → 0.787): it reached the depth-3 chain
`father is-a man is-a money is-a matter`, which the 2-hop `derive` misses.

Tools: `tools/palm_check.cpp` (decoder self-test), `tools/vocab_remap.cpp` (rebuilds the decoder word table on a new corpus), `tools/palm_retrain.cpp` (continues decoder training for a time budget; `--unlikelihood ALPHA` turns on the unlikelihood term), `tools/web_check.cpp` (32 web and rule checks), `tools/bridge_check.cpp` (offline reply check), `tools/reply_bench.cpp` (fixed-prompt reply benchmark), `tools/headspace_check.cpp` (Perlin world, grounding, interactions and trail).

---

## The headspace: a 3D Perlin world under every token

[`src/headspace.{h,cpp}`](src/headspace.h) is a 3D environment built from Perlin noise. It is not a picture beside the chat: every token of every reply is grounded at its own place on the terrain, and the user can change the land and the words it holds.

- **The world.** An island of 64 × 64 world units with a 65 × 65 heightmap. The terrain is improved 3D Perlin noise (Ken Perlin, 2002; permutation table, fade curve, gradient corners) summed as four octaves of fractal noise (`fbm`), with an island rim falloff; the default seed is 20261220 and another seed shifts the island in Perlin space. Height runs about -3 to +4 units.
- **Grounding every token.** A word is placed by a deterministic FNV-1a hash of its letters: the hash picks a point on a golden-angle disc of radius 2 to 29 units, the ground height is the terrain height at that point, the beacon floats 0.9 to 2.0 units above it (from the hash), and the Perlin value under the point is kept with it. The same word always comes back to the same landmark; a new word needs no table. `ground("cat")` sits at (14.24, 1.09, -3.54) with ground -0.70 on the default island.
- **The reply is a walk.** When a reply is committed, each word token is grounded at its home and becomes the world's trail in sentence order. `/api/chat` returns the tokens with `x, y, z, ground, noise`, and `headspace.trail` keeps the last reply. Punctuation is not a landmark.
- **Interaction changes the headspace and the reply.** `POST /api/headspace` takes `{"action":"move","x":..,"z":..}`, `{"action":"terraform","x":..,"z":..,"radius":..,"delta":..}` (a smooth Gaussian raise or dip, up to 128 edits, delta clamped to ±3), `{"action":"pin","word":..,"x":..,"z":..}`, `{"action":"focus","word":..}` (an empty word clears it) and `{"action":"reset"}`. `GET /api/headspace` returns the seed, heightmap, player, edits, pins, focus, nearby word landmarks, focus words and trail.
- **From the world to the words.** The reply loop reads `focusWords()` from the headspace: the focused word (weight 1.0) and every pin within 12 units of the player (weight 0.75) join the web evidence with `0.45 × weight`. Moving the player, pinning a word beside them or clicking a token in the 3D view therefore changes what the next reply talks about; with no focus and no pins in reach the evidence is unchanged, so the fixed-prompt benchmark stays clean. In a live check, focusing `whale` and pinning `money` beside the player gave `Q: what is a man?` → `A: Man is a matter of the whale.` with coherence 1.00.
- **The 3D view.** `GET /` serves the chat and a WebGL panel (no external libraries, raw shaders). The mesh is built in the browser from the server heightmap (heights, finite-difference lighting, height colours); reply tokens are drawn as rising beacons joined by a trail line, pins in gold, the player as a dark marker, with word labels that follow the camera. Drag to orbit, wheel to zoom; click the terrain to move the player or to raise or lower the land (`Move`, `Raise land`, `Lower land`); click a token label or a nearby chip to focus that word; `Reset world` clears edits, pins, focus, trail and player.

See `docs/palm_design.md` §9 for the design notes and §8 for the coherency research.

---

## The growing RNN brain

[`src/hyperbrain.{h,cpp}`](src/hyperbrain.h) scores what comes next. There is
no transformer in the reply path.

- **Every neuron is a compute node.** It holds a 16-wide recurrent state, a
  `16 × 16` recurrent matrix, input and output weights and a bias. The
  2048-wide meaning of a word reaches the cell through one fixed projection
  that keeps the angles between words.
- **Every node owns a domain.** A domain is the group of tokens the node
  answers for, and every token has a learned 16-wide output vector. The score
  of a word is the angle between its vector and the node state.
- **Six nodes to start.** `thing`, `action`, `quality`, `manner`, `link` and
  `other`. They are wired to each other, so the graph is the base for general
  reasoning.
- **One new node every 25 seconds.** The tick adds a node when the real clock
  says 25 seconds have passed. The node takes the far half of the domain that
  predicts its own words worst, split along the semantic plane. It is wired to
  its parent and to the three nearest nodes, and it trains on the recent text
  before it is used. The graph stops at 256 nodes.
- **Deep training at boot.** The texts are downloaded once into `corpus/`:
  the modern Wikipedia intros, Simple English Wikipedia intros, spoken dialogue
  from 40 CC0 plays of the DraCor American Drama Corpus, *Moby-Dick* and
  sixteen more public-domain Gutenberg books, including Darwin's *The
  Expression of the Emotions in Man and Animals* and *On the Origin of
  Species*. They are read as long sentences, up to 1,800,000 words. The graph
  runs each sentence word by word, carries its state forward and trains every
  position against the word that follows. Six epochs, up to 260,000 positions
  each, with a ceiling of 95 seconds. On this machine that is 1.45 million
  positions in 62 seconds, and a boot of about 70 to 90 seconds with the texts
  already on disk. The extra books matter: the reply gets its grammar from
  several voices, not from one author.
- **Geometry, not attention.** The language core scores a candidate by how
  near it sits to the aim on the plane and in the projected space. The brain
  adds its prediction through the same 16-wide projection.
- **The substrate opens the graph.** Attention, integrated information and
  certainty set the gain of every node before a reply. The same field sets
  the weight the brain has in the word choice.

`tools/fetch_modern_corpus.py`, `tools/fetch_simple_wiki.py` and
`tools/fetch_dracor.py` download the two Wikipedia texts and the DraCor
dialogue; `src/corpus_boot.cpp` downloads the Gutenberg books. A download
only runs when its file is missing or empty. The modern script picks its days
from the current date and writes the file only when text arrived, so a failed
run never leaves an empty corpus behind. Script output goes to
`corpus/fetch_modern.log`, `corpus/fetch_simple.log` and
`corpus/fetch_dracor.log`. When a text still
cannot be loaded, the boot log says so and the built-in seed for that source
takes its place, so the modern words never drop out. The sources, their
licences and the candidates that were researched and held back are listed in
[`docs/corpus_sources.md`](docs/corpus_sources.md).

### The self web

[`src/self_web.{h,cpp}`](src/self_web.h) ties every token and every number of
the system into one web. Each tie is one number and it runs both ways: a
lookup from either end gives the same answer.

- **Tokens to tokens.** Every word is tied to the four words that followed it
  most in the corpus, and to the word nearest it in meaning. A word never
  stands outside the web: the boot builds about 15,350 token nodes and 47,000
  ties.
- **The self model to the words.** `readSelf` writes the self view into the
  web: `self:trust`, `self:drift`, `self:temperature`, `self:phi`, the mood
  and the note. Each node is tied to the words of the turn that produced it,
  and those words are tied back. `selfTie(word)` reads that tie.
- **The self model to the brain.** `selfGain()` is `0.55 + 0.9·trust`, and the
  brain multiplies its gain by it, so a self that trusts its own replies
  lets the graph speak. The brain answers back: every node enters the web
  with the tokens it owns, and `brain:loss` is tied to `self:trust` and
  `self:uncertainty`. A new node adds itself to the web when it grows.
- **The field and the memory.** `field:phi`, `field:attention` and the rest
  are tied to the tokens the workspace holds and to the matching self nodes.
  Every exchange adds a memory node tied to its words.
- **The web to the word choice.** `rank()` adds `0.07 × payoff`, where the
  payoff is mostly the tie between the last word and the candidate, so the
  self model and the brain steer the sentence a little at every step. The
  observer reads the web back: the words nearest the self model become its
  anchors.

The self model is therefore not a report at the end of a turn. It reads the
words and it is read by them, and the same holds for the brain, the field and
the memory. The API returns the web in every reply: `web.nodes`, `web.links`,
`web.self_gain` and `web.self`.

The observer also reads the decoder's thought process for the turn: the six
steps `parse`, `retrieve`, `scan`, `propose`, `select` and `commit`, each with
the numbers it worked with, plus the state it ran in (loss, steps, web size,
embedding and bigram counts, scan counts). `/api/chat` returns this in `thought`
and `palm.thought`, the observer keeps it in its journal and `self` report, it
enters `S.internal_thoughts`, and the chat page shows it under each reply. The
trace records the computation; it is not a claim of feeling.

---

## The rest of the engine

The repository still contains the cognitive substrate that surrounded the old
language: integrated information (φ), a global workspace, qualia, episodic
memory, goals, metacognition, a 4D sensory field and the HB-RXR1 reality
consensus tick. Those systems feed the language core through a `Percept`
(valence, arousal, φ, attention) on every reply.

The old constructed vocabulary is still compiled into that substrate (the sensory
field and the token embeddings seed from it), but it no longer produces or reads
language: every reply is chosen from the English lexicon and from the words the
user has taught. The one thing the old language still does is provide a shape
for a word through the semantic embedding, when one exists.

---

## The cognitive substrate in every pathway

[`src/cognition_bridge.{h,cpp}`](src/cognition_bridge.h) publishes the substrate
as one `CognitiveField`. The tick owns the substrate: it applies the replies that
came back, reads the state into the field and publishes it (`publish`). A request
reads that finished field (`snapshot`), so it never walks the live structures
while the tick is writing them. A reply's effect is handed to the tick
(`commit`), never applied by the request that made it. The field holds
`valence`, `arousal`, `phi`, `attention`, `workspace`, `qualia`, `certainty`,
`goal`, `trust`, `memory`, `prediction_error`, `curiosity`, `dominance`, and the
anchors that working memory is holding.

The substrate saturates: integration sits at 0.99, certainty moves between 0.968
and 0.985. A raw copy of those numbers puts every gain at the same place near 1,
so the language chooses every reply the same way. Each channel is therefore
rescaled around the value it is meaningful at, by the band it actually moves in,
with headroom at both ends. A channel that never moves sits at the middle, where
it belongs. The API shows the rescaled field.

| pathway | reads from the field |
|---|---|
| aim of the sentence | workspace anchors, qualia, phi, memory, trust |
| plan length | phi, valence, goal, qualia, certainty |
| number of attempts | phi, prediction error, curiosity |
| sampling temperature | arousal, curiosity, certainty, phi, observer temperature |
| how many input words it chases | attention, workspace |
| word choice | goal (input words), phi (geometry and brain weight), workspace (anchors) |
| brain gain | attention, phi, certainty |
| weight of the brain in a word choice | phi |
| brain learning on a reply | trust and surprise |
| memory grounding | memory |

After the reply, `commit` writes the effect back:

- the reply words enter working memory, and the older ones fade,
- the reply becomes a quale in the conscious buffer,
- feeling moves by the quality of the answer,
- the world model learns which words carry the exchange, and its prediction
  error falls when the reply flowed,
- an open goal that shares a word with the prompt moves forward,
- the self-model records what it said and re-calibrates,
- the reward, curiosity and intrinsic drive follow,
- the words of the reply enter the sensory window that the field reads.

The API returns `field` and `effect` with every reply, so the substrate is
visible on each turn. The field is the snapshot the tick published, so an effect
shows on the next tick, about 100 ms later. A reply is one sentence of up to 14
words, generated one word at a time. The prompt and the workspace pull every
word of it through the aim; nothing is filled into a pattern.

---

## Self-observation, memory and active training

[`src/introspection.{h,cpp}`](src/introspection.h) holds three loops that run
around the language core.

**The observer** reads the state — valence, arousal, φ, attention, the size of
the lexicon and the words learned — and compares it with its own running
average. It gives the core a bias vector built from words (`steady`, `clear`,
`heavy`, `wonder` and so on), a sampling temperature, and a few anchor words.
The observer also reads every reply, writes one line about it (how many of the
prompt's words stayed, how varied and how long it was), and updates its trust
and calibration. Its last 64 notes are kept, and they are saved with the state.

**The memory loop** keeps each exchange as an episode with a vector on the
semantic plane. When a new prompt arrives, the loop finds the nearest
remembered exchanges and returns their blended vector and up to two anchor
words. That vector pulls the aim of the next reply before a word is chosen, so
memory is a grounding point, not a separate chat log. Unused episodes fade; the
store holds at most 256.

**Active training** rehearses the system's own exchanges while it runs. Every
100 generations the trainer picks a high-quality reply it produced, filters out
repetitive and very short ones, and calls `Language::rehearse` with a weight of
`0.10 + 0.35 × quality`. A rehearsal adds the transitions that reply took and
the prompt-to-reply association, but below the weight of a live user turn. New
input is still learned first, on every message.

### Reasoning per token and per sentence

The composer records why it chose each word: which term carried the choice
(context, meaning, topic or use), the runner-up it beat, and both scores. When a
sentence closes it writes a note (the closing word, whether it stayed on the
prompt, and that the next sentence restarts from the prompt). At the end it says
which of the three attempts it kept and why. These traces are available as
`lastTokenReasoning()`, `lastSentenceReasoning()` and `lastReasoningSummary()`,
and the chat API returns the summary.

---

## Boot animation

The `I.R.I.S` aperture is drawn in ASCII at startup from the logo: a hexagonal
ring of six blades around a dark centre, which opens, turns, and then types
`I . R . I . S .` under it. Set `IRIS_NO_ANIM=1` to skip it, or run without a
terminal and the compact static mark is printed instead.

---

## Bare-metal companion OS

`make os` builds a separate 32-bit x86 ISO at `output/iris-os.iso`. The companion target has a GNU assembly BIOS bootloader, a freestanding C kernel, an animated VGA mode-13h 256-color GUI, PS/2 keyboard and mouse polling, and the existing seed corpora embedded in the image. It has no WebUI, network, or runtime dataset download path. The hosted C++ model and its `src/headspace.*` implementation remain unchanged; the companion GUI does not display the headspace. See [`os/README.md`](os/README.md) for build requirements, controls, and verification limits.

```bash
make os        # build the bootable ISO
make os-check  # validate the ISO and embedded payloads
```

---

## Build

Requirements: a C++23 compiler, `make`, ncurses (`libncurses-dev`), OpenMP.

```bash
make            # build for the current platform (output/iris)
make linux      # build the Linux binary
make windows    # cross-compile the Windows binary with Zig
make both       # build both platforms
make debug      # -g -O0 build
make rebuild    # clean and build again
```

On Windows, `make windows` needs Zig (`make install-zig`).

Run it:

```bash
make run        # build and start
./output/iris
```

---

## The interface

The TUI is deliberately minimal. A cyan ground, black ink, one header, one line
of state and the last exchange.

```
 I.R.I.S                                            Kiba Labs, LLC
  φ 0.412   valence +0.12   words 442   learned 38   gen 728

 you   hello
 iris  hello, I am here with you.

 q quit    s save    i api
```

| key | action |
|-----|--------|
| `q` | quit (state is saved) |
| `s` | save the state now |
| `i` | API input note |

The same conversation is available over HTTP at `http://localhost:8080`.
The port comes from `IRIS_PORT`: `IRIS_PORT=3000 ./output/iris` makes the app
listen on 3000 itself, which is what the preview panel reaches. The web client
at `GET /` shows the chat beside the 3D headspace: a Perlin island rendered with
WebGL, the reply's tokens grounded on it, and controls to move, raise or lower
the land, focus a word and reset the world.

The plan for the next language model — a small PaLM-style decoder, tokens
grounded in the self web, semantic reasoning over a typed graph, and the
substrate wired into the loop — is in
[`docs/palm_design.md`](docs/palm_design.md).

---

## HTTP API

| route | body | returns |
|-------|------|---------|
| `GET /` | — | the web client |
| `POST /api/chat` | `{"message": "hello"}` | `{"status":"ok","response":"...","self":"...","reason":"...","palm":{...,"coherence":0.57},"headspace":{...}}` |
| `GET /api/headspace` | — | the 3D world: seed, heightmap, player, edits, pins, focus, nearby, focus words, trail and tokens |
| `POST /api/headspace` | `{"action":"move","x":0,"z":0}` · `terraform` (`x,z,radius,delta`) · `pin` (`word,x,z`) · `focus` (`word`) · `reset` | the new world state |
| `POST /api/save` | — | `{"status":"saved"}` |
| `POST /api/load` | — | `{"status":"loaded"}` |

```bash
curl -s -X POST http://localhost:8080/api/chat \
     -d '{"message":"hello"}'
```

---

## Project layout

```
src/
  iris_language.{h,cpp}   the language core: semantic vectors, the plane, context window, learning
  main.cpp                the cognitive loop, the TUI, save/load
  agi_api.{h,cpp}         the HTTP API and web client
  web_server.{h,cpp}      the HTTP server
  consciousness_*.{h,cpp} integrated information and coherence
  metacognition_module.*  self-model
  introspection.*         self-observer, memory loop, active training
  hyperbrain.*            the growing RNN brain: nodes, domains, deep training
  palm.{h,cpp}            the PaLM-style decoder: block, training, vocabulary, checkpoint
  semantic_web.{h,cpp}    the typed web of meaning, rule engine and vector binding
  palm_bridge.{h,cpp}     the cognitive cycle: web, decoder, substrate, verification
  headspace.{h,cpp}       the 3D Perlin-noise world: terrain, token homes, interactions
  headspace_ui.h          the web page: chat and the WebGL headspace view
  corpus_boot.*           downloads the corpora and reads them as sentences
  boot_animation.*        the ASCII I.R.I.S aperture at startup
  memory_system.*         episodic memory
  goal_planning.*         goals from valence
  grammar_engine.*        grammar helpers
  uac.h, struct.h, state.h  shared state and declarations
  win_console.h           console wrapper for the Windows build
  curses_compat.h         ncurses on Linux, the wrapper on Windows
modules/                  optional Python helpers (not part of the build)
os/                       bare-metal companion bootloader, C kernel, VGA GUI and input drivers
tools/embed_datasets.py   build-time corpus packer for the companion ISO
tools/make_iso.py         ISO9660 and El Torito image writer
tools/os_check.py         companion ISO structure and payload checks
```

---

## State

`state.dat` holds the engine state, including the learned language. It is written
on `s` and on exit, and loaded at startup when present. Delete it to start from
the seed language.

---

## License

© Kiba Labs, LLC. All rights reserved.
