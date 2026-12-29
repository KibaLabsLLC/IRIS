# Making I.R.I.S a small PaLM-style conversational engine

Research notes and a build plan. Written after the stock predictor was removed,
against the code that is in `src/` now: the language core (`iris_language`), the
growing RNN brain (`hyperbrain`), the self web (`self_web`), the cognitive field
(`cognition_bridge`), the observer/memory/trainer (`introspection`) and the
substrate modules (`consciousness_*`, `metacognition_module`, `memory_system`,
`goal_planning`, `enhanced_reasoning`).

## Status: built

All eight steps of the plan are in the tree now. `src/palm.{h,cpp}` is the
decoder (3 layers, d_model 96, 4 heads, d_ff 384, context 64, 4,096-word
vocabulary, 835,968 parameters, AdamW, checkpoint `model/palm.bin`).
`src/semantic_web.{h,cpp}` is the typed web: 28,065 nodes, 21,313 edges and
3,060 triples (258 solid facts beside the `near` links), with personalised
PageRank, a rule engine (`prove`, `derive`, `deriveTree`, `contradicts`),
grounded vectors and SUBJ/REL/OBJ vector binding. `deriveTree` is the depth-3
tree search over derived claims: a node is a claim, a step the rule engine
cannot prove or that repeats a word is pruned, and depth is capped at 3. Relation extraction is strict: the loose
`the X of the Y` part-of rule and the `makes` / `brings` cause rules were
removed, modifier words (adjectives, participles, adverbs, numbers) are
rejected, repeats raise confidence by 0.05, and only facts with confidence at
least 0.60 reach `prove`, `derive`, `relationTokens`, `lookup` and the reply
loop.
`src/palm_bridge.{h,cpp}` is the cycle: spread and derived facts bias the
decoder logits, K = 3 to 6 attempts are drawn, the grammar gate and the rule
engine verify them, and the best one is kept. The substrate enters through
workspace anchors, the open goal, `phi`, qualia, curiosity and the number of
attempts. The model trains 90 s at first boot and then in a background thread
(40 s every 45 s) to `model/palm.bin`; the learning rate falls with the total
step count and long runs checkpoint every 30 s. After the long training runs:
328,933 steps, 7.15M tokens (about 14 passes over the 500k-token corpus), and
held-out loss 4.18 (ppl 65) on 300 fixed corpus sentences, down from 5.13
(ppl 169) before the runs. The reply loop was tuned with it: the reply opens on
the prompt's subject word and the decoder continues from it; web evidence is
light so the decoder leads; a reply must name a prompt word, contain a verb
and, for `what is ...` questions, put a linking verb after the subject; text
clean-up fixes clipped endings, `i` → `I`, `a` → `an` and hanging glue words.
Two pieces of the reasoning loop followed. Relation tokens from the web are
written into the decoder context before the subject (`kind animal kind pet
cat`; one-word relation labels, at most 4 triples ranked by salience). For
`why` / `how` / `compare` questions the loop runs the depth-3 tree search over
derived claims (`deriveTree`); its chains are shown in `/api/chat` and their
new words join the derived facts. Tuning is measured: `tools/reply_prompts.txt`
holds 24 fixed prompts and `tools/reply_bench.cpp` answers them 3 times each
with fixed seeds and a fixed field, then reports coverage, validity,
subject-first, linking verb, length, decoder confidence, grounding and
quality, with `--save` / `--compare` for before and after numbers
(`tools/reply_bench_baseline.txt` is the recorded baseline). On the same model
(352,486 steps) the relation tokens and tree search moved quality 0.730 →
0.747 and link_second 0.476 → 0.762 over the 24 prompts; a two-word `is a`
label was measured worse (quality 0.719, link_second 0.405) and replaced.

Two more steps followed. **Coherence** (see §8): the reply loop now measures
coherence on every attempt, penalises a content word that joins neither the
topic nor the anchored content word before it, caps a reply at 12 new tokens
with a small length cost, rejects clipped endings after a determiner, pushes
linking verbs 3.0 logits for definitions and tries a planned sentence from a
solid `is-a` claim. On the same 352,486-step snapshot the 24-prompt benchmark
moved coherence 0.314 → 0.568, coverage 0.882 → 0.926, link_second 0.762 →
0.952, grounding 0.311 → 0.465, length 10.15 → 11.38, lp 0.735 → 0.730 and
quality 0.747 → 0.780 (the score now includes coherence and the length cost).
**Headspace** (see §9): `src/headspace.{h,cpp}` builds a 3D island from fractal
Perlin noise (improved 3D Perlin, four octaves, 65 × 65 heightmap, seed
20261220), gives every word a deterministic home on the terrain, grounds every
token of every reply there (trail in `/api/headspace` and `/api/chat`), and lets
the user move, terraform (raise or lower the land), pin and focus words through
`POST /api/headspace`. A focused word and pins near the player join the reply
evidence, and `GET /` now shows the 3D world with WebGL beside the chat.

---

## 1. What PaLM is

Facts from Chowdhery et al. 2022, "PaLM: Scaling Language Modeling with
Pathways" (<https://jmlr.org/papers/volume24/22-1144/22-1144.pdf>):

- **Dense decoder-only Transformer.** Next-token prediction with a causal mask.
  Not a mixture of experts.
- **One block.**
  `z = LN(x)`, `y = x + Attention(z) + MLP(z)`.
  Attention and feed-forward run in parallel on the same normalised input
  (the GPT-J form), not one after the other. Pre-LayerNorm. Final LN before the
  output projection.
- **SwiGLU MLP.** `MLP(u) = (Swish(uW1) ⊙ (uW3)) W2`, `Swish(a) = a·σ(a)`.
  Three matrices, `d_ff = 4·d_model`.
- **Multi-query attention (MQA).** Many query heads, one shared key head and
  one shared value head. It shrinks the KV cache at decode time.
- **RoPE.** Rotary position embeddings on queries and keys.
- **Tied input/output embeddings, no biases** anywhere (LayerNorm keeps its
  learned scale). With tied embeddings the logits are scaled by
  `1/√d_model`.
- **Vocabulary 256,000** SentencePiece tokens (whitespace kept, numbers split
  into digits), context 2,048 tokens.

| model | layers | d_model | query heads | head size | d_ff |
|---|---:|---:|---:|---:|---:|
| 8B | 32 | 4,096 | 16 | 256 | 16,384 |
| 62B | 64 | 8,192 | 32 | 256 | 32,768 |
| 540B | 118 | 18,432 | 48 | 256 | 73,728 |

**PaLM 2** changed the training objective more than the block: a tuned mixture
of denoising objectives in the spirit of UL2 (span corruption, prefix
completion, extreme denoising), plus a wider and cleaned data mixture. The
report does not disclose a new tokenizer or the exact objective mixture
(<https://arxiv.org/html/2305.10403v3>, <https://arxiv.org/abs/2205.05131>).

**Flan-PaLM** is PaLM instruction-tuned on 1,836 tasks, including nine
chain-of-thought sets with written rationales (74,730 examples). Instruction
tuning did not change the architecture; it taught the model to follow written
instructions and to use intermediate steps
(<https://arxiv.org/html/2210.11416>). That is the part that makes a base
model feel like a conversation partner. PaLM 2's Instruct variants added full
dialogue tuning on top.

**Decoder-only vs T5/UL2.** T5 is encoder-decoder with bidirectional input
attention and a cross-attention decoder. UL2 is an objective framework, not an
architecture; it works with either backbone. I.R.I.S needs one causal decoder:
it must continue a conversation, not translate a fixed input.

Open reference code: `lucidrains/PaLM-pytorch`
(<https://github.com/lucidrains/PaLM-pytorch>) implements the block above
(parallel attention/MLP, shared LN, SwiGLU, RoPE, MQA, bias-free linears, tied
embeddings). Watch its defaults: head size 64, embedding init 0.02, no logit
scaling — set values explicitly if we want the paper's block.

---

## 2. What to copy for a CPU-only C++ model

A few MB of text cannot support a billion parameters. With the corpus already
downloaded (`corpus/`: modern Wikipedia intros, Simple English Wikipedia
intros, spoken dialogue from 40 CC0 DraCor American Drama Corpus plays,
Moby-Dick and sixteen more public-domain Gutenberg books — see
[`corpus_sources.md`](corpus_sources.md) — about 1.70M words) a realistic target
is **1–5 million parameters**.
That still buys real next-token grammar and fluent short sentences, far beyond
the current trigram + RNN-brain path.

Keep:
- causal decoder, next-token cross-entropy,
- pre-LN, residual stream, weight tying,
- parallel attention + MLP (cheap and exact to PaLM),
- SwiGLU (three matrices; `d_ff = 4·d_model`),
- RoPE (few lines of code, no learned position table),
- no biases, logit scale `1/√d_model`,
- a subword tokenizer (BPE trained on `corpus/` and `seed_modern`, 4k–16k
  tokens) so words like `internet` are one or two pieces, not letters.

Drop or defer:
- 256k vocabulary (softmax cost),
- MQA at tiny width (saves cache that is already tiny; harmless to keep as an
  option, but plain multi-head is simpler to verify),
- Pathways/distributed training (it fed the paper's name),
- 2,048-token context (use 128–256; long context costs quadratic attention).

### Two concrete configurations

| config | layers | d_model | heads | head size | d_ff | ctx | vocab | params | fp32 size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **tiny** (first) | 4 | 128 | 4 | 32 | 512 | 128 | 8k | ≈ 1.6M | 6.5 MB |
| **small** (next) | 6 | 256 | 8 | 32 | 1024 | 256 | 16k | ≈ 10.6M | 42 MB |

Training cost, `2·N·T` multiply-adds (bf16/fp32 mix not available on plain
CPU; fp32 with AVX2 and OpenMP):
- tiny, 10M tokens, 4 epochs: `2·1.6M·40M ≈ 1.3·10^14` flops. At ~20 GFLOPS
  across cores that is about 1.7 hours. With a cap (e.g. 90 s at boot, then
  continue on a background thread and checkpoint to `model.bin`) it refines
  itself every run, like the RNN brain does today.
- Start by measuring the real speed on this machine (one forward+backward step
  per config) before committing to an epoch count.

Boot order: load `model.bin` if present; else random init; train for a fixed
time budget; save; serve. The current RNN brain did 1.45M positions in 62 s;
the transformer will be slower per position, so the time budget is the dial.

### How this changes the reply path

Today a word is chosen by hand-tuned scores (0.46 trigram, 0.26 plane distance,
0.24 brain, …). With a real decoder the **transformer logits are the base
score**; the substrate and the grounding web become additive terms on logits (or
a soft prefix), not the whole decision. That is the deepest change and the
reason to do it.

---

## 3. Deep grounding: each token in a web

The research on knowledge-graph LMs (KGLM, K-BERT, KnowBERT, ERNIE, KG-BART:
see the reference list) agrees on one point: grounding enters **at the mentions
that are in play**, as extra structure next to the token, not as one vector
averaged over the vocabulary. For this engine the self web (`self_web.cpp`) is
already the graph; the work is to make it typed, directed and used by the
transformer.

### 3.1 A typed, weighted, directed graph

Replace bare ties with edges `(source, relation, target, weight, provenance)`:

| relation | example | source |
|---|---|---|
| `next` | `the → cat` | corpus counts (exists) |
| `near` | `warm ≈ joy` | embedding cosine (exists) |
| `is-a` | `cat → animal` | patterns "a cat is an animal", "cats are animals" |
| `part-of` | `wheel → car` | pattern "the wheel of a car" |
| `antonym` | `hot × cold` | contrast patterns + distributional test |
| `cause` | `rain → wet` | "because", "so", "makes" patterns |
| `agent/action/patient` | `dog → chase → cat` | subject-verb-object triples parsed from corpus |
| `self:*`, `field:*`, `brain:*` | existing | substrate (exists) |

Do **not** mix relation signs: `antonym` and `near` are both strong ties but
they pull in opposite directions. Keep one weight per relation type and give
each type its own transform.

### 3.2 How the graph reaches the transformer

Three layers, in order of effort:

1. **Grounded input embedding** (cheap, do first).
   For token `w` in context `C`, compute a personalised PageRank / diffusion
   from `w` over the typed graph with a small number of steps
   (`p ← α·s + (1-α)·Pᵀp`; or `h ← (1-λ)x + λP h`), mix the result into the
   token embedding: `e_w = LN(E[w] + β·g_w)`. `g_w` is a graph vector kept at
   128–256 dims (the 2048-d table is 123 MB; propagate a projection, not the
   whole thing). This gives every token a web-shaped meaning, including words
   with thin corpus counts.
2. **Relation tokens in the attention window** (K-BERT style). Built in
   `palm_bridge.cpp`. When a token names an entity with a few edges, insert its
   top-k triples as extra context tokens before the mention: at most 4 solid
   triples, ranked by salience (how many prompt words touch the same triple),
   with one-word relation labels the vocabulary knows (`is-a` → `kind`,
   `part-of` → `part`, `cause` → `cause`, `antonym` → `opposite`), e.g.
   `kind animal cat`. The decoder reads context causally, so the tokens sit
   before the subject word. The two-word `is a` label was tried first and
   measured worse; it reads as grammar and pulls the reply off the subject.
3. **Vector-symbolic memory** (for reasoning, see §4).
   Encode triples as semantic pointers: `t = (SUBJ ⊛ cat) + (REL ⊛ eat) +
   (OBJ ⊛ fish)` with circular convolution (`⊛`) binding and vector addition
   bundling; unbind with the approximate inverse and clean up by nearest
   neighbour over the vocabulary. This stores a relation in a fixed 512-d
   vector and answers "what does the cat eat?" approximately. Use FFT for
   `⊛` (naive is O(D²)). Useful as a fast relational cache, not as the graph
   of record.

### 3.3 Learning the relations without a labelled source

The corpus is plain text, so relations must be extracted with patterns and
counts:
- `X is a Y` / `X are Ys` / `Y such as X` → `is-a`,
- `the X of a Y` → `part-of`,
- `X causes Y` / `X makes Y` / `Y because of X` → `cause`,
- sentence subject-verb-object pairs (the POS tagger in `grammar_engine`
  can seed this) → agent/action/patient,
- antonymy: high cosine in context (same neighbours) + low attribution
  similarity (they rarely replace each other in the corpus), or a small
  curated list for the top 200 words.

Keep provenance so a bad edge can be dropped.

---

## 4. Semantic reasoning

"Semantic reasoning" here means: explicit, checkable steps over meaning, not
longer text. The research review (LINC, chain-of-thought, self-consistency,
tree-of-thoughts, RoG, active inference) points to a small set that fits a CPU
engine:

1. **Structured scratchpad.** A per-turn table of typed entries:
   `claim(w, relation, x, confidence, source)`. Filled by parsing the prompt
   and recalled triples; transformed by rules; then rendered to English by the
   transformer. Kept in memory, shown in the API for inspection.
2. **Rule engine over the typed graph.** Transitivity of `is-a` and `part-of`,
   symmetry of `near`, classical negation for `antonym`, modus ponens on
   `cause`. Ten rules cover most short inferential chains. Every derived edge
   carries the rule that made it and the two premises.
3. **Retrieval from the graph and memory.** For each content word of the
   prompt, spread activation a few hops; the top nodes become context tokens
   and workspace entries. This is the "semantic" half of reasoning — meaning
   is reached, not just string-matched.
4. **Multiple paths with a verifier.** Sample K completions (K = 3–6, the
   existing attempt loop). Score each with: rule-engine consistency (does it
   contradict an antonym or a known `is-a`?), how many prompt words it
   answers, how much the graph supports it (sum of edge weights along its
   content words), and the LM's own log-likelihood. Keep the best. This is
   self-consistency with an explicit verifier instead of a vote.
5. **Tree search over steps** only when a question has a "why/how/compare"
   shape (detected by the prompt words). Each node is a derived claim; prune
   when the rule engine rejects the step. Depth cap 3. Built as `deriveTree`
   in `semantic_web.cpp` and called from the reply loop: steps run over solid
   `is-a`, `part-of` and `cause` edges, a step is pruned when `prove` fails or
   the next word is already on the path, at most 12 claims are kept and
   `/api/chat` reports them in `tree`.
6. **Active inference.** Prediction error from the field sets the number of
   extra samples and whether to ask a clarifying question when the best
   candidate scores near the runner-up. Uncertainty is a reason to probe, not
   to guess.

---

## 5. Putting the substrate in the middle of the transformer

The research on Global Workspace Theory with neural networks (VanRullen &
Kanai 2021; Goyal et al. 2022; Juliani et al. 2022; LIDA) supports one strong
pattern: keep a **bounded shared workspace** that modules write to and read
from. I.R.I.S already has the workspace, φ, qualia, memory, goals, a self model
and an observer. Wire them to the new model at these points, not as a report
at the end:

| substrate | where it enters the transformer | what it changes |
|---|---|---|
| **Global workspace** | a fixed block of context slots (e.g. last 16 positions before the prompt) rewritten each tick from the top workspace entries | what the model is "thinking about" right now; the broadcast that Goyal's shared workspace models |
| **φ / integration** | gate on the residual update of the first and last block, `y = x + φ_gate·(Attn + MLP)`, and on the weight of graph vs logits | how strongly the layers are coupled; high φ → more coherent, lower temperature |
| **qualia** | a soft prefix vector (projected to `d_model`) prepended to the hidden state | the felt state colours the next tokens, like a mood |
| **attention schema / metacognition** | measured from attention maps: entropy per head, which tokens got mass; a small predictor learns to forecast the next step's focus | self-monitoring; when the schema is surprised, request a second sample (self-consistency) |
| **episodic memory** | retrieve top-k past exchanges into context slots; ground their vectors in the same web | continuity across turns |
| **goals** | written as tokens into the workspace block | steers generation toward an open goal |
| **curiosity / prediction error** | temperature and sampling K; rate of online training (the trainer already rehearses) | exploration, learning after a surprise |
| **self web / self model** | graph vectors in §3; `self:trust` scales how much the graph and the brain add to logits | confidence in its own answer |
| **active inference loop** | after decoding: prediction error → update beliefs, memory, and if high, retrieve or ask | a real perception-action cycle, not a single pass |

This is the "cognitive cycle" the literature describes for LIDA and the
shared-workspace models: parse → retrieve → propose → select in workspace →
generate/reason → verify → commit to memory and self-model. The transformer is
the generator inside that loop; the substrate owns attention, persistence and
verification.

IIT φ here is a functional proxy (integration of the workspace and layers). It
is never evidence of experience; keep that label honest in the docs.

---

## 6. Build plan (in order, each step measurable)

1. **Tokenizer.** Byte-level BPE trained on `corpus/` + `seed_modern`, 8k
   merges, saved to `model/tokenizer.bin`. Encode/decode round-trip test.
2. **PaLM block in C++.** `src/palm.{h,cpp}`: RMS/LayerNorm, RoPE, causal
   multi-head attention (optionally MQA), SwiGLU, parallel block, tied
   embeddings, no bias. Forward only first; compare output shape/loss on a
   fixed batch against a Python reference (numcheck) within 1e-4.
3. **Training loop.** AdamW, gradient clipping, time-budget training, checkpoint
   `model/model.bin`, resume. Measure tokens/s and loss curve on held-out
   sentences (perplexity). Target: beat the current trigram+RNN bits/word.
4. **Decoder integration.** Replace the hand-scored word choice with
   `logits = LM(ctx) + α·graph_ground + β·substrate + γ·prompt_answer_bonus`;
   keep the existing grammar gate and the subject rule as small biases.
5. **Typed web.** Extend `self_web` with relation types and provenance; add
   the extraction patterns; add PPR diffusion and grounded embeddings (§3.2).
   Measure: probe sentences for `is-a` / `antonym` / `part-of` retrieval.
6. **Semantic reasoning.** Scratchpad + 10-rule engine + verifier + K-sample
   selection + depth-3 tree for how/why/compare. Measure on 30 hand-written
   entailment/contradiction prompts.
7. **Substrate wiring.** Workspace slots, φ gate, qualia prefix, attention
   schema, active-inference probe. A/B each on a fixed prompt set (fluency,
   prompt-word share, contradiction rate, latency).
8. **Conversation.** Instruction-formatted pairs (short answers, questions,
   corrections) and a memory of the dialogue; no stored canned replies.

### Metrics to keep honest
- held-out perplexity (LM only), before/after each step;
- prompt-word share and grammar-gate failures (existing scripts);
- relation probes (is-a, antonym, part-of) top-1/top-5;
- contradiction rate under the rule engine;
- latency per reply on this machine.

---

## 7. Risks

- **Data**: a dozen MB of prose will not produce a general assistant. Set
  expectations: fluent, topical, short replies; knowledge limited to the
  corpus + what the user teaches.
- **CPU training**: transformer throughput may be 10–30× slower per token than
  the RNN brain. Budgeted training (boot + background) and a tiny config are
  the mitigation; measure before sizing up.
- **Grounding noise**: pattern-extracted relations will be wrong sometimes.
  Carry provenance, keep a confidence, require two sources for strong edges.
- **Over-claiming consciousness**: workspace and φ are engineering controls.
  Say so in README and API docs.

---

## 8. Coherence

### 8.1 What the research says

Local coherence is a property of the entities of a text: a sentence holds
together when its entities form a connected chain with the topic. The entity
grid (Barzilay & Lapata 2008) scores a text by how entities appear, persist
and shift across sentences; the entity graph of Guinaudeau & Strube (2013) and
the `Cohere` toolkit (2016) turn that into a graph centrality score. For
generation from a knowledge graph, coherence-enhanced text planning (CETP,
SIGIR 2021) keeps each sentence on a connected sub-graph of entities, and
structure-aware KG-to-text generation (EMNLP 2023) scores plans before writing.
Decoding work agrees from the other side: a small model's token distribution
alone is a poor sentence objective. Contrastive decoding (ACL 2023) notes that
repetition and topic drift are worse in small models; distributional
constraints (ACL 2018) steer a reply toward the topic distribution of the
prompt; `Taming Repetition in Dialogue Generation` (2021) and the practical
guide of Xie (2018) list repetition penalties, n-gram blocking and explicit
per-step constraints as the cheap fixes.

The common recipe is therefore:

1. define the coherence signal on the output (topic-anchored entity chain),
2. constrain every decoding step with it (not only the final score),
3. keep the sentence near the topic distribution and stop it before it drifts,
4. plan from the graph when a fact is available,
5. measure before and after on fixed prompts.

I.R.I.S already had a repetition penalty, a content-word block and n-gram
blocking. The missing pieces were 1, 2, 3 and 4.

### 8.2 What was built

All in `src/palm_bridge.cpp`:

- **Coherence metric** (`coherenceOf`, `last_coherence`, `palm.coherence`,
  `reply_bench` column `coherence`). Content words (glue words and punctuation
  are skipped; relation labels count as content) are checked in order. A
  content word counts when it is in the topic (a prompt word, a derived fact,
  or a web evidence word in the grounded set: weight at least 0.15, at most
  the 12 strongest words) or when it is a direct web neighbour (`neighbours`,
  any relation, weight at least 0.25) of a prompt or derived word, or of a
  grounded core word. A relation label can stand on the anchored content word
  after it. There is no multi-hop chain: `ocean → indian → team → season`
  no longer counts as coherent. The metric is `coherent / content`. Evidence
  is gated so a larger corpus cannot flood the loop: spread mass ≥ 0.03
  (×0.6), neighbour weight ≥ 0.25 (×0.30; a link below 0.25 is never used for
  coherence), relation-token targets 0.20, derived words 0.25, tree claims
  0.22 at depth 1 less 0.04 per hop; the flow bonus is 0.6 for links of weight
  ≥ 0.25.
- **Drift guard at each step.** `Tuning.coherenceHard` is true by default:
  while drawing, a content word that is neither in the topic nor directly
  linked (weight ≥ 0.25) to a prompt/derived core word is never drawn. The
  old 6.0-logit penalty path stays for `reply_bench --hard 0`.
- **Length control.** `maxNew` is 10; words past 8 cost 0.015 in the attempt
  score; K is 3–6 attempts and, if none passes the gate, up to 10 more with
  the sampler opened. The score weights are 0.06 lpNorm + 0.16 coverage +
  0.17 grounding + 0.23 grammar + 0.24 coherence + 0.02 derived + 0.02
  subject-first + linking bonus (0.05 for definitions, 0.02 otherwise) + 0.05
  planned − 0.015 per extra word − 0.40 per contradiction. Decoder
  log-probability is kept small because the model is small; grammar,
  coherence and grounding carry the score.
- **Grammar gate.** Hard breaks: a clipped ending (`s`, `t`, `d`, `m`, `re`,
  `ve`, `ll`) after a determiner; a determiner + `notAfterDeterminer` word
  (`the how`, `a be`); wrong article (`a elephant`, `an table`); `a`/`an` with
  a mass noun (`a money`, `an air`); `a`/`an` + plural (`a videos`; `fish` and
  `sheep` are exempt); `is`/`was` + plural; two determiners; `are been`;
  pronoun and noun number agreement; a dangling end (`... the.`, `... was.`);
  a content word three times. Soft breaks (score 1 − 0.25 each): determiner +
  adjective with no noun after it (`a domestic.`), conjunction + preposition,
  `was not.`. The same article and determiner rules prune choices while
  drawing, and a drawn tail is trimmed before the gate sees it.
- **Definition shape.** The linking-verb push right after the subject is 4.0
  logits; EOS is allowed only after 3 words, a verb and no dangling end, with a
  +1.5 logit bonus when two content words are already used.
- **Plans.** For a definition question, `tell`, `why`, `how` and `compare`
  prompts the loop builds up to two planned sentences and scores each with
  `finalizeAttempt` like a drawn attempt. The claim plan takes a provable
  outgoing `is-a` fact whose subject is the prompt subject, skips self,
  vowelless, non-vocab and noisy objects, and builds `X is/are a/an Y.` or a
  bare quality frame (`Cat is domestic.`). Its teacher-forced log-probability
  skips tokens outside the 4,096-word vocabulary (the closing `.` used to fail
  the whole plan). The evidence plan takes the top grounded neighbour
  (neighbour weight ≥ 0.30, evidence ≥ 0.15) and uses the same frames
  (`Sky is blue.`, `Whale is a fish.`). A typed claim is preferred unless the
  evidence plan scores 0.05 higher. The plan is a general frame, not a stored
  answer; a drawn attempt can still beat it. `trace` says `plan kept` when
  the planned frame is the reply, `plan not kept` when a drawn reply wins,
  and `plan none` when no plan was built.

### 8.3 Measured result

This section records the earlier round on the 352,486-step snapshot, 24 fixed
prompts, 3 fixed seeds each, `tools/reply_bench.cpp`. The current loop and its
measured result are in §12.

| metric | before | after | delta |
|---|---:|---:|---:|
| coverage | 0.882 | 0.926 | +0.044 |
| valid | 1.000 | 1.000 | +0.000 |
| subject_first | 0.958 | 0.958 | +0.000 |
| link_second | 0.762 | 0.952 | +0.190 |
| length | 10.15 | 11.38 | +1.22 |
| lp | 0.735 | 0.730 | −0.004 |
| grounding | 0.311 | 0.465 | +0.154 |
| coherence | 0.314 | 0.568 | +0.254 |
| quality | 0.747 | 0.780 | +0.032 |

The "before" row is the same loop with only the coherence metric added, so the
other numbers are unchanged from the previous baseline. `quality` is the
bridge's own score and its formula now includes coherence and the length cost,
so its delta is not like-for-like. The guard penalty was chosen by measurement:

| penalty | coherence | link_second | lp | length | quality |
|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.440 | 0.952 | 0.724 | 10.10 | 0.759 |
| 1.4 | 0.448 | 0.929 | 0.733 | 10.67 | 0.758 |
| 1.8 | 0.499 | 0.929 | 0.736 | 11.08 | 0.769 |
| **2.2** | **0.568** | **0.952** | **0.730** | **11.38** | **0.780** |
| 2.6 | 0.657 | 0.857 | 0.720 | 11.68 | 0.781 |

2.6 pushes coherence higher but breaks the definition shape (link_second) and
lowers decoder confidence; 2.2 keeps both. The metric is a web-based proxy, not
a human rating; the replies are still generated by an 835,968-parameter decoder
and are not true answers.

After the corpus grew to 65,771 sentences and 1,329,438 words, the decoder was
rebuilt on the new 4,096-word table (`tools/vocab_remap.cpp`,
`tools/palm_retrain.cpp`: 3,227 shared rows, 869 new rows seeded from context
neighbours, 37,479 more steps at learning rate 0.0012 in 600 s) and the
evidence thresholds were tightened as listed above. On the expanded corpus,
against the 0.568 coherence / 0.780 quality baseline, this gives coherence
0.807, quality 0.817, grounding 0.493, coverage 0.965, lp 0.733, link_second
1.000, subject_first 0.986 and length 11.79. That run is now
`tools/reply_bench_baseline.txt`.

A later run trained a fresh decoder from random weights on the expanded corpus
with no old checkpoint (`tools/palm_retrain.cpp --scratch`: new 4,096-word
table from the corpus, random init, cosine learning rate 0.002 → 0.0002). It
ran 306,963 steps in 3,300 s (about 8× the warm-start retrain). Bench against
the saved baseline: quality 0.830 vs 0.817, coherence 0.844 vs 0.807, lp 0.754
vs 0.733, coverage 0.970 vs 0.965, subject_first 1.000 vs 0.986, valid 1.000,
link_second 1.000, length 11.42 vs 11.79, grounding 0.478 vs 0.493.

Next, the spoken text of the 40 CC0 plays in the DraCor American Drama Corpus
was pulled with `tools/fetch_dracor.py` into `corpus/dracor_am.txt`. It adds
26,200 sentences and 372,223 words, 22% of the text and 28.5% of the training
sentences. The corpus grows to 91,961 sentences and 1,701,598 words, and the
semantic web to 44,569 nodes, 50,255 edges and 9,223 triples. A fresh scratch
retrain (254,570 steps in 3,300 s, loss 4.595) scored quality 0.791 and
coherence 0.753; it also pushed `computer` out of the 4,096-word table, so
"what is a computer?" lost its subject. A warm-start retrain that keeps the
old 4,096-word table (69,370 steps in 900 s, learning rate 0.001 → 0.0002,
total 386,275 steps) gives, against the saved baseline, coverage 0.984 vs
0.965, subject_first 1.000 vs 0.986, link_second 1.000, length 11.15 vs
11.79, lp 0.747 vs 0.733, grounding 0.506 vs 0.493, quality 0.837 vs 0.817
and coherence 0.879 vs 0.807. The semantic web alone, with the earlier
checkpoint loaded on the dialogue corpus, gives quality 0.841 and coherence
0.851; the dialogue retrain adds 0.028 coherence but costs 0.004 quality
against that web-only row.

---

## 9. Headspace: a 3D Perlin-noise world

`src/headspace.{h,cpp}` and `src/headspace_ui.h`.

### 9.1 The world

- **Perlin noise.** Improved Perlin noise in 3D (Ken Perlin, 2002): the 256-entry
  permutation table, quintic fade curve, gradient corners; clamped to [-1, 1].
  `fbm(x, z, 4)` sums four octaves (amplitude halved, frequency doubled, third
  axis `0.37 + 0.61·octave`).
- **The island.** 64 × 64 world units, heightmap 65 × 65 (4,225 samples). Height
  is `fbm((x+ox)·0.042, (z+oz)·0.042, 4) × 8.0 × rim`, where `ox`, `oz` come
  from the seed (default 20261220) and `rim = 1 − 0.55·max(|x|,|z|)^6` sinks the
  edge. On the default seed height runs −2.91 to +3.76.
- **Edits.** `terraform(x, z, radius, delta)` adds a Gaussian bump or dip
  (`delta · exp(−d² / 2σ²)`, `σ² = 0.5·radius² + 0.25`) to the height; at most
  128 edits, `radius` 0.5 to 10, `delta` clamped to ±3; zero delta is ignored.

### 9.2 Grounding every token

A word is normalized (lower case, letters, digits, apostrophe). FNV-1a over its
letters gives a 64-bit hash `h`; three slices `a, b, c ∈ [0, 1]` place it on a
golden-angle disc: `radius = 2 + 27·√a`, `angle = 2π·b + 0.12·radius`, clamped to
the island. The token's `ground` is the terrain height at (x, z), `noise` is the
Perlin value there, and its beacon is `y = ground + 0.9 + 1.1·c`. The placement
is a pure function of the word, so the same word always returns to the same
landmark and no vocabulary-sized table is needed.

`commitReply(words)` grounds every word token of the reply in order (skipping
punctuation, at most 32) and stores it as the world's `trail`. `/api/chat`
returns `headspace.tokens` with `x, y, z, ground, noise` for every reply token;
`GET /api/headspace` returns the trail and the current snapshot.

### 9.3 Interaction and feedback

- `move(x, z)`: moves the player (clamped to the island edge).
- `terraform(x, z, radius, delta)`: raises or lowers the land; the heightmap,
  every token's `ground` on that spot, pins and the mesh change with it.
- `pin(word, x, z)`: places a word landmark (at most 32; re-pinning moves it).
- `focus(word)`: names one word the headspace holds; `focus("")` clears it.
- `reset()`: clears player, edits, pins, focus and trail.

`focusWords()` returns the focused word (weight 1.0) and pins within 12 units of
the player (weight 0.75). The reply loop adds them to the web evidence as
`0.45 × weight` before the grounded set is built, so the next reply can use the
word and the coherence guard treats it as on-topic. With no focus and no pin in
reach the evidence is unchanged. Verified live: with player at (5, −3), pin
`money` at (6, −3) and focus `whale`, `/api/chat` for `what is a man?` returned
`Man is a matter of the whale.` with coherence 1.00 and grounding 1.00, and
`headspace.focus_words` was `[whale 1.0, money 0.75]`.

### 9.4 API and 3D view

`GET /api/headspace` and `POST /api/headspace` (`action`: `move`, `terraform`,
`pin`, `focus`, `reset`) return one JSON snapshot: `seed, size, grid, min, max,
heights[4225], player, edits, pins, focus, nearby, focus_words, trail, tokens`.
`POST /api/chat` embeds the same snapshot in `headspace`, with `tokens` set to
the reply that just ran.

The page at `GET /` (`src/headspace_ui.h`) has no external assets. Its WebGL
panel builds the island mesh from `heights` (height colours, finite-difference
lighting, distance fog), draws the reply tokens as points above the terrain
joined by a trail line, pins in gold and the player in dark grey, and places
HTML word labels by projecting each landmark with the same view-projection
matrix. Drag orbits, the wheel zooms, a click casts a ray against the heightmap
and either moves the player or terraforms. Clicking a token label or a nearby
chip POSTs `focus`; `Reset world` POSTs `reset`. Without WebGL the panel shows
a note and the chat still works.

`tools/headspace_check.cpp` checks Perlin determinism, range and continuity,
fBm, the heightmap, seed changes, token homes (deterministic, on the terrain,
beacon above ground), clamping, terraform raise/lower and far-field isolation,
pins, nearby, focus words, the trail and reset.

---

## 10. All-token preload, scan, unlikelihood and decoding fixes

### 10.1 What was built

- **Web preload.** `Web::preload(tokens)` adds every decoder vocabulary token as a node
  when it is missing; `Web::contains(word)` reports node membership. All 4,091 word
  tokens of the dialogue model were already nodes (they come from the corpus), so this
  adds 0 nodes. Boot logs the preload counts.
- **Headspace preload.** `World::preload(words)` grounds every vocabulary token on the
  Perlin island and keeps the table as a cache; `preloadedCount()` and the snapshot
  field `preloaded_tokens` report it, and `ground()` returns the cached home. Terraform,
  re-seeding and reset mark the cache dirty and refresh heights on the next lookup, so a
  preloaded home still matches the current terrain (checked by `headspace_check`). All
  4,091 word tokens hold a home.
- **All-token scan.** In `reply()` one pass over all V = 4,096 vocabulary slots builds
  `ScanRow` per token: web node, topic membership (prompt, derived, grounded set), web
  neighbour of a topic word with its link weight, evidence weight, headspace home and
  terrain height. Tokens grounded by both the web and the island get a start bonus
  `biasScale × 0.35 × linkWeight`. The trace reports `scan 4096/web 64/home 4091`; the
  `/api/chat` reply still returns the grounded trail.
- **Tuning.** `palm_bridge.h` has a `Tuning` struct with defaults: coherence penalty 6.0,
  hard coherence off, glue repeat 1.2, four-gram penalty 4.0, look-back off. The bench
  exposes `--coh`, `--hard`, `--glue`, `--fourgram`, `--lookback`, `--lb-threshold` and
  prints the active tuning. The guard penalty was raised from 3.0 to 6.0 after the sweep
  below; the hard mode (`--hard 1`) skips an off-topic content word instead of penalising
  it and gave the same bench result. `Stats` now carries `preloaded_tokens`, `scan_tokens`,
  `scan_web_grounded` and `scan_headspace_grounded`.
- **Unlikelihood training.** `palm.cpp` adds the Welleck et al. (2020) term to the
  gradient: prior content tokens in the context (glue words skipped, at most 8 unique,
  newest first) get `−α·log(1 − p_c)`; the logit gradient is `α·k_c·(e_c − p)` with
  `k_c = p_c/(1 − p_c)`. `Model::setUnlikelihood(alpha)` (clamped 0..2) sets it and
  `palm_retrain --unlikelihood ALPHA` exposes it. `Stats.unlikelihood` reports the value.

### 10.2 Measured results

24 fixed prompts, 3 fixed seeds each, `model/palm.bin` (390,173 steps). The base row is
with the new loop (preload, scan, penalty 6.0):

| run | coherence | grounding | lp | length | coverage | quality |
|---|---:|---:|---:|---:|---:|---:|
| base model, new loop | 1.000 | 0.637 | 0.746 | 11.93 | 0.991 | 0.866 |
| base model, old penalty 3.0 + scan | 0.816 | 0.553 | 0.732 | 11.57 | 0.986 | 0.833 |
| penalty 4.0 | 0.986 | 0.594 | 0.744 | 11.89 | 0.995 | 0.857 |
| penalty 5.0 | 0.995 | 0.642 | 0.740 | 11.88 | 0.991 | 0.864 |
| hard coherence gate | 1.000 | 0.637 | 0.746 | 11.93 | 0.991 | 0.866 |
| four-gram 8.0 + glue 2.0 (at penalty 6.0) | 1.000 | 0.649 | 0.732 | 12.06 | 0.995 | 0.862 |
| look-back 0.5 | 0.833 | 0.621 | 0.538 | 11.24 | 0.984 | 0.770 |

Unlikelihood warm-start runs from the base model (120 s, learning rate 0.001 → 0.0002,
about 9,500 steps each) on the same bench with penalty 6.0:

| α | total steps | coherence | grounding | lp | quality |
|---:|---:|---:|---:|---:|---:|
| 0 (control) | 399,702 | 1.000 | 0.586 | 0.750 | 0.861 |
| 0.25 | 399,880 | 1.000 | 0.547 | 0.756 | 0.858 |
| 0.5 | 399,436 | 0.995 | 0.536 | 0.758 | 0.856 |
| 1.0 | 399,842 | 1.000 | 0.533 | 0.762 | 0.855 |

Unlikelihood lifted `lp` over the control (0.750 → 0.762 at α = 1.0) and kept coverage at
1.000 at α = 0.5, but lowered grounding and the bridge score, so the base model stays
installed. The bench mean of coherence is 1.000; a single unfixed run can still differ
(the offline check drew one reply with coherence 0.50). `tools/reply_bench_baseline.txt`
is updated to the new base row.

---

## 11. Lexicon seed and self-observation

The corpus now fills the host embedding and bigram tables at boot
(`seedCorpusLexicon` in `src/main.cpp`). Before this the reply path never wrote
to them, so the boot log and `state.dat` showed `0 embeddings, 0 bigrams`.
The seed takes the 1,024 most frequent corpus words and gives each a 1,024-dim
embedding: PPMI over a 3-token co-occurrence window, projected with 24 signed
random dims per word, normalized to unit length. The 30,000 most frequent
adjacent pairs among the 12,000 most frequent words fill `bigram_counts`.
Words and pairs already loaded from `state.dat` are kept. Each turn adds up to
12 new word embeddings and runs `processNGramsFromTokens` on the prompt and the
reply. A boot check logged `lexicon seeded — 1024 embeddings, 30000 bigrams`;
after two turns `state.dat` held 1,027 `E:` lines and 30,005 `BG:` lines.

The PaLM bridge now records its thought process in `Stats.last_thought`:
six `ThoughtStep` entries (`parse`, `retrieve`, `scan`, `propose`, `select`,
`commit`), each with the counts and scores the cycle used. `Observer` gains
`observeThought(thought, state)`, which journals the line and includes it in
`stateReport()`; `generateResponse` calls it with the decoder state (loss,
steps, web nodes/edges, embedding and bigram counts, scan counts) and pushes
the note into `S.internal_thoughts`. `/api/chat` returns `thought` and
`palm.thought` (plus `palm.preloaded`, `palm.scan`, `palm.scan_web_grounded`,
`palm.scan_headspace_grounded`), the TUI shows the last thought line, and the
chat page shows a `state & thought` block under each reply.

The trace exposed three reporting faults, now fixed in the same file. The
reply opened on the question word instead of the subject (`How you are been ...`);
the fallback seed order now puts a pronoun subject first, so it opens `You are`.
The grammar gate passed `are been` and scored a broken sentence 1.00; it now
rejects `are been`/`is been` and pronoun-be agreement errors, and a graded
score counts determiner misuse (`the how`, `a be`) and a dangling `was not.`.
The commit note said every token was "grounded at headspace homes"; it now
separates tokens with a home from tokens the web or the field grounds. For
questions about its own state ("how are you", "how do you feel", "how's it
going") the bridge answers from the observed field: mood from
valence/arousal/phi, and high/moderate/low from trust. The matcher takes only
these state forms and a few state words after them. Other questions that open
the same way, like "how is it made?" and "how are they?", do not match and go
through the decoder. The trace marks this as
a planned self-state sentence and scores it like any attempt.
`Observer::afterReply` reads the decoder's grammar score, so a reply that fails
its gate lowers trust. A boot check on the saved state returned `You ask how I
feel. I feel clear, and my trust is high.` with grammar 1.00, coherence 0.83
and grounding 0.83. The model weights and semantic web are unchanged. With the
harder gate the old loop scored coverage 0.991, valid 1.000, coherence 1.000,
grounding 0.584 (was 0.637) and quality 0.840 (was 0.866). The drop came from
selection: attempts that had passed the old gate became invalid, so other
attempts were kept. Section 12 rebuilds the score and the plans; with the same
harder gate and the grounding tie-break the loop now scores grounding 0.918
and quality 0.878.

---

## 12. What limited the decoder and where the replies stand now

The reply loop was rebuilt in `src/palm_bridge.cpp` and `src/palm_bridge.h`.
The raw decoder is fluent but generic on a 836k-parameter model (4,096 words,
390,173 steps, loss 3.391): asked "what is a cat?" it produced common frames
such as "Cat is an american actor." / "a american actress", and given the old
reply loop it produced "Cat is a part of the where you are not to be." Six
limits caused that:

1. **The coherence metric was easy to satisfy.** Relation labels (`part`,
   `kind`, `type`, `cause`, `opposite`) and most glue words were left out of
   the content check, and `coherenceOf` walked unbounded link chains, so
   `ocean → indian → team → season` scored 1.00.
2. **Weak links and a high evidence bar.** Web links below weight 0.25 were
   accepted, while the grounded set demanded weight ≥ 0.45, which left most
   prompts with only the subject word grounded (cat had only {cat}).
3. **The claim plan was always rejected.** The closing `.` is not in the decoder
   vocabulary, so `buildClaimAttempt` returned false whenever any token was
   missing; it also accepted incoming triples (`machine is-a computer` gave
   "Machine is a computer.").
4. **The gate saw untrimmed tails.** Attempts were judged before the hanging
   tail was trimmed, so a gate fail was cleaned up after the decision.
5. **No grammar checks for common breaks.** Nothing rejected `a/an + plural`,
   `a money`, `is/was + plural`, `a + adjective` with no noun, or a dangling
   end, and `Dog is mammal.` / `Cat is a domestic.` passed as clean.
6. **Decoder log-probability led the score (0.36).** Fluent word soup with high
   `lp` could beat a clean short sentence.

What changed: relation labels now count as content; coherence uses only
direct web neighbours (weight ≥ 0.25) of prompt/derived or grounded core
words with no chains; the evidence threshold is 0.15 and links below 0.25 are
ignored; the claim plan skips missing-vocab tokens and incoming triples; drawn
tails are trimmed before the gate; the grammar gate and draw guard enforce the
rules above; and a general evidence plan (`S is <quality>.` / `S is a/an <noun>.`)
sits beside the claim plan. Only words at or above the 0.15 evidence bar
with a web link of at least 0.30 fill the evidence frame; an unusable
candidate is skipped before the top two are picked, so it cannot hide a
usable word behind it. A noun from the question, a plural candidate and a
singular count noun after a plural subject are skipped, and a mass noun takes
no article (`Country is air.`). The score gives most weight to grammar (0.23)
and coherence (0.24), then grounding (0.17) and coverage (0.16), with decoder
`lp` at 0.06 and a 0.05 planned bonus. Selection keeps the best valid attempt,
with a grounding tie-break: a valid attempt with more grounded content words
wins when its score is within 0.02 of the top score. A hard grammar break
still fails the gate, and the trace reports the kept grammar score with its
hard and soft break counts, so the tie-break never hides a grammar problem.
No reply is stored per prompt; every plan is a frame filled from a learned web
claim or grounded evidence.

Measured on `model/palm.bin` (390,173 steps, loss 3.391), 24 prompts, 3 runs
each, old baseline vs this loop:

| metric | old baseline | now | delta |
|---|---:|---:|---:|
| coverage | 0.991 | 0.942 | −0.049 |
| valid | 1.000 | 1.000 | +0.000 |
| subject_first | 1.000 | 1.000 | +0.000 |
| link_second | 1.000 | 1.000 | +0.000 |
| length | 11.93 | 5.06 | −6.87 |
| lp | 0.746 | 0.212 | −0.534 |
| grounding | 0.637 | 0.918 | +0.281 |
| coherence | 1.000 | 1.000 | +0.000 |
| quality | 0.866 | 0.878 | +0.012 |

The coherence value is 1.000 under both metrics, but the new metric is
stricter (labels count and chains are gone), so the old 1.000 was partly an
artefact of the chain rule. `quality` uses a new formula, so its delta is not
like-for-like either; grounding, length and the replies below are direct
observations. The lower coverage comes from short plans that answer one word
of a two-word prompt ("Internet is a network." for "how does the internet
work?"). Examples from the fixed bench:

| prompt | old reply | new reply |
|---|---|---|
| what is a cat? | Cat is a part of the where you are not to be. | Cat is domestic. |
| what is a dog? | Dog are not the there is a part of the where it is. | Dog is a mammal. |
| what is a machine? | Machine was a part of the where he was. | Machine is a computer. |
| what is a whale? | Whale is a part of the fish in the where he is. | Whale is a fish. |
| tell me about a city | City is a part of the place of a group of species. | City is a place. |
| why is the sky blue? | Sky blue was the part of the where it was to be. | Sky is blue. |
| how does the internet work? | Internet was a work in the we were at the which he was. | Internet is a network. |

The evidence-frame filter changed one bench prompt: `what is a country?`
gives "Country is air." instead of "Country is a service of the air."
(grounding 0.67 → 1.00, quality 0.830 → 0.920). "Air" is grounded evidence
(0.178) and a web neighbour of "country" (0.48); it was always over the bar,
but the top-two cut used to keep a plural word that no frame can use. The
other low-grounding prompts did not change: `work` has only `pdf` above the
evidence bar and `pdf` is rejected (no vowel); `time` has no word above the
bar but the prompt word; `ships` has only the prompt words `ships` and `sail`,
and a noun from the question is not used as a predicate. So those replies
stay as they are, and the evidence bar was not lowered.

The remaining weak spots come from the learned web, not from canned text:
"House is an eyesore.", "Ocean is atlantic.", "Man is a philanthropist." and
"Computer is an invention." are all grounded in the corpus, and the
non-definition prompts are still drawn: "Time was the hollywood of a champion
and the elapsed.", "Work is the independent of the screen.", "Whale is a fish."
is the corpus's claim (it is not zoologically correct). A human judge would
still find many replies thin or odd; they are short, grammatical, on-topic
sentences from the learned web, not encyclopedia answers.

---

## References

PaLM: <https://jmlr.org/papers/volume24/22-1144/22-1144.pdf> ·
PaLM 2: <https://arxiv.org/html/2305.10403v3> ·
UL2: <https://arxiv.org/abs/2205.05131> ·
Flan: <https://arxiv.org/html/2210.11416> ·
T5: <https://arxiv.org/abs/1910.10683> ·
PaLM-pytorch: <https://github.com/lucidrains/PaLM-pytorch> ·
CoT: <https://arxiv.org/abs/2201.11903> ·
Self-consistency: <https://arxiv.org/abs/2203.11171> ·
Tree of thoughts: <https://arxiv.org/abs/2305.10601> ·
LINC (neuro-symbolic): <https://aclanthology.org/2023.emnlp-main.313/> ·
KGLM: <https://aclanthology.org/P19-1598/> ·
K-BERT: <https://ojs.aaai.org/index.php/AAAI/article/view/5681> ·
KnowBERT: <https://aclanthology.org/D19-1005.pdf> ·
ERNIE (entity fusion): <https://aclanthology.org/P19-1139/> ·
KG-BART: <https://ojs.aaai.org/index.php/AAAI/article/view/16796> ·
KG-BART/Numberbatch retrofitting: <https://ojs.aaai.org/index.php/AAAI/article/view/11164> ·
WordNet relations: <https://wordnet.princeton.edu/documentation/wninput5wn> ·
node2vec: <https://snap.stanford.edu/node2vec> ·
Poincare embeddings: <https://proceedings.neurips.cc/paper/2017/hash/59dfa2df42d9e3d41f5b02bfc32229dd-Abstract.html> ·
GAT: <https://arxiv.org/abs/1710.10903> ·
Semantic Pointer Architecture: <https://compneuro.uwaterloo.ca/research/spa/semantic-pointer-architecture.html> ·
SPA/HRR: <https://www.nengo.ai/nengo-spa/user-guide/spa-intro.html> ·
VSA survey: <https://pmc.ncbi.nlm.nih.gov/articles/PMC10588678/> ·
Global workspace (Goyal et al.): <https://arxiv.org/html/2103.01197> ·
VanRullen & Kanai: <https://www.cell.com/trends/neurosciences/fulltext/S0166-2236(21)00077-1> ·
Juliani et al. (Perceiver): <https://escholarship.org/uc/item/2g55b9xx> ·
LIDA: <https://aaai.org/papers/0011-fs07-01-011-%EF%80%A0lida-a-computational-model-of-global-workspace-theory-and-developmental-learning> ·
IIT (Tononi): <https://pmc.ncbi.nlm.nih.gov/articles/PMC543470> ·
Attention Schema Theory: <https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2015.00500/full> ·
Wilterson & Graziano: <https://www.pnas.org/doi/10.1073/pnas.2102421118> ·
Active inference: <https://doi.org/10.1162/NECO_a_00912> ·
NARS-GPT: <https://github.com/opennars/NARS-GPT> ·
Entity grid (Barzilay & Lapata): <https://aclanthology.org/J08-1001.pdf> ·
Cohere local coherence toolkit: <https://aclanthology.org/L16-1649.pdf> ·
CETP KG coherence planning: <https://dl.acm.org/doi/10.1145/3404835.3462865> ·
Structure-aware KG-to-text: <https://aclanthology.org/2023.emnlp-main.537.pdf> ·
Contrastive decoding: <https://aclanthology.org/2023.acl-long.687.pdf> ·
Distributional constraints: <https://aclanthology.org/D18-1431.pdf> ·
Taming repetition: <https://arxiv.org/pdf/2112.08657> ·
Text generation practical guide: <https://cs.stanford.edu/~zxie/textgen.pdf> ·
Perlin improved noise (2002): <https://mrl.cs.nyu.edu/~perlin/noise/> ·
Perlin noise (1985): <https://doi.org/10.1145/325165.325247>
