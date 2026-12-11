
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
[`src/iris_language.cpp`](src/iris_language.cpp). It starts from a seed dialogue
of about 360 exchanges across many subjects — work, study, science, feelings,
music, small talk — so a subject has several examples to lean on instead of one
generic sentence. It chooses each word from the meaning it is grounded to and the
words that tend to follow the context.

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

### Longer sentences

The reply is planned from the state: `12 + 8·φ + 6·|valence|` words, at least 10
and at most 26, with no sentence longer than 14 words and no more than two
sentences. A sentence ends where sentences tend to end in the language seen so
far (`endProbability`), and a new sentence restarts from the prompt so it stays
on the subject.

Each reply is composed **five times** and the attempt that reads best is kept.
An attempt is scored by its length, its variety, its content, how many of the
input's words it answered, and its flow: how well each word follows the word
before it in the transitions the language has seen. Counts, not opinions.

Inside a clause, each slot is filled in turn. The conditional probability of a
candidate given the word already in front of it is normalised against the best
candidate for that slot, so the best follower scores `1.0` and the rest score
below it. That term carries the largest weight (`0.34`); meaning (`0.20`), the
transformer's next state (`0.10`), the words of the input (`0.12`), association
with the prompt (`0.08`), prior use (`0.06`) and coverage of the input (`0.10`)
fill the rest. Without the normalisation a bigram probability in `[0, 0.3]`
would be drowned by a semantic number in `[0, 1]`, and a sentence would stop
following itself.

### Answering every word of the input

Every content word of the input is a **target**. A target is answered when the
reply uses it, or a word learned beside it:

- each word choice prefers a candidate that answers a target still open,
- a noun the first clause did not use becomes the subject of the second clause,
- a noun that is still open after that gets a short clause of its own,
- a three-word phrase may not repeat inside a sentence, so the decoder does not
  loop,
- the article agrees with the noun: `the stories`, not `a stories`.

The plan line reports the result, for example `answered 6 of 8 input words`.
Function words (`the`, `is`, `you`) carry the grammar and need no answer of
their own.

The candidates are sampled from a softmax over the top of the pool, so I.R.I.S is
not deterministic. A short grammar gate removes the worst output (`the the`,
`a are`, `I is`, a bare verb after a bare verb, `the` after `to`), and any pair
of words is used once per sentence. Only the first sentence of a reply can be a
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
- a word the book used once waits for more context before it can fill a slot,
- the transformer is asked about the twelve best candidates for a slot, not
  about every word,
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

## The transformer core

[`src/transformer_core.{h,cpp}`](src/transformer_core.h) is the arithmetic core
that scores what comes next.

- **Heads and depth.** 145 hidden layers. Every layer has an attention branch
  and a feedforward branch, computed **in parallel on the same input**.
- **245 SwiGLU dense layers.** The first 100 hidden layers carry two SwiGLU
  feedforward layers and the other 45 carry one: `100 × 2 + 45 × 1 = 245`.
- **128 ReLU dense layers.** Each of the first 128 hidden layers carries one
  ReLU layer, so the model runs `245 + 128 = 373` dense layers.
- **About 128k weights per dense layer.** A SwiGLU layer is `3 × 32 × 1360`
  (130,560 weights). A ReLU layer is `2 × 32 × 2048` (131,072 weights). The
  dense stack holds about 48.8 million weights.
- **RoPE tokenizer.** The tokenizer turns words into tokens and gives every
  position a rotation. Attention reads order from those rotations, not from a
  position table.
- **SwiGLU.** A SwiGLU layer is `down(swish(up(x)) * gate(x))`. A ReLU layer
  is `down(relu(up(x)))`.
- **Semantic geometry.** A token embedding is the word's 2048-dimensional
  semantic vector. A fixed projection carries it into the 32-wide working
  state, so the 145 layers stay affordable. The attention adds the
  semantic-plane term of the context to its own score.
- **Context window.** `CONTEXT_WINDOW = 1024` words of history.
- **Semantic shape.** A vector is described by eight band energies, a radius,
  an angle and a roughness. The next-word score uses the shape match as one
  of its three terms: meaning, shape, and fit with the context.

The deep stack is a fixed geometric map. Its output head learns online from
the transitions I.R.I.S. observes, on each reply and on each rehearsal.
The language core calls the transformer for every word it considers, and the
score enters the choice with a weight of `0.18`.

The learned output head is saved in `state.dat` with the rest of the state and
loaded at boot, so its online learning is not lost on a restart.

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
| word choice | goal (input words), phi (transformer weight), workspace (anchors) |
| transformer attention | phi gain on meaning and on shape |
| transformer score | phi and valence weights on meaning, shape and fit |
| output-head learning rate | trust, surprise, phi |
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
shows on the next tick, about 100 ms later. Replies run to 16-20 tokens when the
prompt and the workspace give it something to say: each open input noun takes a
clause of its own, then up to two workspace nouns, then the system's own view.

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

The same conversation is available over HTTP at `http://localhost:8080`.

---

## HTTP API

| route | body | returns |
|-------|------|---------|
| `GET /` | — | the web client |
| `POST /api/chat` | `{"message": "hello"}` | `{"status":"ok","response":"...","self":"...","reason":"..."}` |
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
  transformer_core.*      145-layer transformer, RoPE, SwiGLU, semantic shape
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
