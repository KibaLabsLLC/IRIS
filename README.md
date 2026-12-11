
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

### One speaker at a time

The screen loop and the HTTP handler both drive the language core. Every public
entry point (`respond`, `speak`, `observe`, `rehearse`, `save`, `load`, the
hooks) takes one recursive lock, so a reply is never built while the observer
replaces the self state under it. This is what keeps a long reply whole when a
request arrives while the screen is ticking.

The learned language is saved with the rest of the state in `state.dat` and
loaded on the next start.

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
  the modern text, *Moby-Dick*, *The Great Gatsby*, *The Hound of the
  Baskervilles*, *Frankenstein*, *Pride and Prejudice* and *Alice in
  Wonderland*. They are read as long sentences, up to 500,000 words. The graph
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

`tools/fetch_modern_corpus.py` downloads the modern text. The download only
runs when `corpus/` is empty; a boot without a network reads the built-in
corpora instead.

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

The web interface at `http://localhost:8080` is not a chat. It is the stock
predictor described in the next section. The port comes from `IRIS_PORT`:

```bash
IRIS_PORT=3000 ./output/iris   # the app listens on 3000 itself, no proxy
```

The page is rendered once, in C++, from the same snapshot that `GET
/api/market` returns. It has no script. A meta refresh reloads it every 10
seconds, and the **Sync data** and **Refresh** buttons are plain links (`/sync`
and `/`). Server and browser therefore cannot show different numbers.

---

## The stock predictor

The web page no longer talks. It reads 22 US stocks and their sector ETFs, and
it predicts stocks. The language core still runs in the TUI, but the browser is
a market terminal.

The engine runs the cross-sectional formula on daily bars, for each stock i at
day t:

```
u = R - Beta*S                    Beta from the 60 bars before t
u = u - sum(lambda*F)            12 principal components of the residual
e = u - sum(lambda*F)            the PCA-adjusted residual
f = loadings 1..12, log SD(u), 60-day return
z = (f - mean(f)) / SD(f)        coordinates in the cross-section
d = sqrt(sum((z(i) - z(n))^2))   distance to every other stock
q = exp(-d^2/h) / sum(KNN)       h = median neighbour distance squared
X = cumsum(e) over 60 bars
Y = cumsum(e - sum(q*e)) over 60 bars
OU fit on each path:             b' = b + (1+3b)/60, valid if 0 < b' < 0.95
gain = (1-b'^H)(mu - x_now)      net of M*c, c = 0.0005 per side
var = sigma^2 (1 - b'^(2H))
p = Phi(|gain'| / sqrt(var))
drive = sum(pi(x) * p(x) * gain'(x) / var(x), x = X, Y)
target = demeaned drive, gross exposure 1
weight += k(target - weight)     partial adjustment
pi(x) = max(pi(x) exp(eta real(x) / SD(real)), floor), renormalised
```

Fixed constants: `H` 5, `M` 2, `k` 0.3, `eta` 0.3, `floor` 0.1, `KNN` 8, `c`
0.0005. pi starts at 0.5/0.5 on every run, lives in memory only and is never
saved.

### The cognitive substrate inside the formula

Three parts of the engine are wired into the predictor, not bolted on:

- **The RNN brain** reads each stock's regime as a sequence of state words
  (`up`, `down`, `flat`) and learns their order on the history before the test.
  Its expected direction raises or lowers `p`. The size of that effect is the
  `tilt` gene, and evolution switches it off when it does not earn money. It is
  off now: `tilt` 0.00.
- **The self web** holds the stock graph. Every stock is tied to its nearest
  peers by `q`, and the market book writes the self model: trust follows the
  holdout, and the self gain that comes back scales the brain tilt.
- **The cognitive field** sets the speed of self-evolution: curiosity opens the
  mutation step, attention adds mutations.

### Self-evolution

The genome holds the free choices around the formula: neighbour count, the scale
of `h`, the adjustment speed `k`, the learning rate `eta`, the floor, the cost
multiplier `M`, the horizon `H`, the brain tilt and the 14 feature weights.

The engine tries one mutant about four times a second. It keeps a mutant only
when the score improves by more than 0.02. The score is not one window: it is
the mean Sharpe of four contiguous folds of the selection period, less half the
spread. A gene that helps only one regime does not survive.

The last 20% of the bars are a holdout the evolution never sees. The dashboard
shows the holdout, not the selection score. The genome is saved to
`market/genome.txt`; pi is not saved.

### Data

`market/prices.csv` holds `symbol,date,close`. It has 30 symbols (22 stocks, 7
sector ETFs and SPY) and 501 daily bars to 2026-12-10.

The bars come from the Yahoo chart endpoint. It is free, needs no API key and
no signup:

```
https://query1.finance.yahoo.com/v8/finance/chart/AAPL?range=2y&interval=1d
```

The engine pulls all 30 symbols 30 seconds after boot, then every six hours. It
merges the new bars into `market/prices.csv` and rebuilds the cross-section.
The pull takes about 6 seconds and runs in its own thread, so the page keeps
answering. The **Sync data** button does the same pull on demand.

If the network is down or the reply is empty, the engine keeps the cached file
and the page says `cached bars · fetch failed`. The endpoint is public and
unofficial, so it can change; the cached file keeps the predictor working if it
does. The pull uses `curl`, which must be on the host (it is on this Linux
build).

### Measured

Fresh boot, no saved genome, 22 stocks and 501 bars, 11 Dec 2026:

| what | value |
|------|-------|
| genome generations | 426 (32 kept) |
| selection Sharpe (4 folds, 209 days) | 2.10 |
| **holdout Sharpe (53 days, unseen)** | **0.83** |
| holdout return | +2.43% |
| holdout hit rate | 49.1% |
| max drawdown | 5% |
| daily turnover | 0.25 |
| expert trust pi | 0.86 X / 0.14 Y |

The holdout is only 53 days, so 0.83 is a small sample, not proof. The number is
shown as it is.

---

## HTTP API

| route | body | returns |
|-------|------|---------|
| `GET /` | — | the market dashboard |
| `GET /api/market` | — | the full read: predictions, book, pi, self, evolution, equity, peers |
| `POST /api/market/refresh` | — | pull fresh bars now: `{"status":"refreshed","note":"live · 30 symbols · 1 new bars"}` |
| `GET /sync` | — | pull fresh bars, then redirect to `/` (the Sync button) |
| `POST /api/save` | — | `{"status":"saved"}` |
| `POST /api/load` | — | `{"status":"loaded"}` |

```bash
curl -s http://localhost:8080/api/market | head -c 400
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
  market.{h,cpp}          the stock predictor, its substrate wiring and its evolution
  corpus_boot.*           downloads both corpora and reads them as sentences
  market/prices.csv       symbol,date,close bars for the predictor
  boot_animation.*        the ASCII I.R.I.S aperture at startup
  memory_system.*         episodic memory
  goal_planning.*         goals from valence
  grammar_engine.*        grammar helpers
  uac.h, struct.h, state.h  shared state and declarations
  win_console.h           console wrapper for the Windows build
  curses_compat.h         ncurses on Linux, the wrapper on Windows
modules/                  optional Python helpers (not part of the build)
```

---

## State

`state.dat` holds the engine state, including the learned language. It is written
on `s` and on exit, and loaded at startup when present. Delete it to start from
the seed language.

---

## License

© Kiba Labs, LLC. All rights reserved.
