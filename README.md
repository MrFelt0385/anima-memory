# anima-memory — a human-inspired memory for Hermes Agent

A small Hermes plugin (manifest v2) + a stdlib-only memory engine (`mem.py`).
Memory stops being one static blob of notes: it becomes **dated markdown topics**
that enter the context **only when they matter** — a wake packet at the first
turn, a compact mini-packet when your message touches a known subject, a
**return loop** when the packet cannot answer (search the store, else record a
dated *absence*), and **deadline alerts** when time has passed.

No LLM call, no cloud. The engine is Python 3.10+ stdlib only; embeddings are optional
(the affinity gate falls back to lexical matching when `sentence_transformers` is absent).

Landing page: https://mrfelt0385.github.io/anima-memory/ · Bench scripts: [`bench/`](bench/README.md)

## At a glance (v0.7.2 — 2026-12-20)

- **LongMemEval oracle 500** (official judge, deepseek-v4.1-flash reader): **0.858** (v34, 429/500) —
  above Mastra's published 84.2 (gpt-4o), Zep 71.2, GPT-4o full-context 60.6, Mem0 v1 49.
- **LoCoMo full 1986** (F1): **0.273** record (v28, tied by v32) · v34 0.265.
- **After a real compaction** (a ≤ 220-word summary): summary alone **0.670** → summary + re-wake
  **0.880** (discordant +22 / −1, McNemar p < 0.0001). After a total erasure: 0.100 → 0.860.
- **Live-memory comprehension bench** (6 dated questions, 7 expected facts, flash reader): mini-packet
  **2/7 → 6/7** on the live store after the v0.7.1 fixes, 6/7 on the frozen corpus; wake packet 2/7
  (it is an index), raw-journal RAG 2/7.
- **Growth bench** (11 → 132 topics = 12 months of a store, flash reader): trigger 4/4, off-topic
  0/6, comprehension 6/7 at 11 / 33 / 66 / 132 topics; wake 355 → 409 tokens (alerts kept even with
  60 open topics); after a write the embeddings refresh in ~50–85 ms (incremental cache;
  before 1 539 ms at 132 topics); one 48-month topic (240 journal lines) still answers 6/7;
  worst case (near-identical cloned topics) drops to 3/7.
- **Cache** `topics()` ×118 (11 topics) to ×156 (1000 topics); **dated corrections** 0/12 → 12/12.
- **Context cost**: ~615 fixed tokens per request (−58 %), wake 327 tokens once per session,
  mini-packet ≤ 260 tokens when a topic is touched.
- **Memory reachable**: 11 dated topics ≈ 52 000 chars (~13 000 tokens), ×13 the old 4 000-char cap,
  no cap. Épreuve 64/64, portable selftest 15/15.

## What it does

*v0.7.2* (2026-12-20): **it holds when the store grows over months** (banc « grossissement »).
Stem match at 5 letters from both sides (calculs ≈ calculé, seuils ≈ seuil); a long journal line is
condensed to its head clause + the clauses holding a query word (« l'app constate un dépassement de
seuil (48h/sem, 44h moy/12 sem, 10h/j, 11h repos) »); the `## État` paragraph keeps its 200-char
floor inside the budget (junk blocks are dropped before it); the wake budget is paid first on the
topic lists, never on deadline alerts; the embedding cache is incremental (one write re-encodes
one topic); the affinity gate accepts an unambiguous lexical hit (score ≥ 5, 1.5× the runner-up,
affinity ≥ 0.77). Growth bench: 11 → 132 topics, 6/7 comprehension, 4/4 triggers, 0/6 false
triggers; a topic of 240 lines (48 months) still answers 6/7.

*v0.7.1* (2026-12-20): **the packet carries the facts.** Cuts land on a sentence or clause boundary
(never mid-word or on an em dash: « début décemb… » no longer loses the 30/11-06/12 window); journal
lines are selected by IDF over the topic's own lines plus a 6-letter stem match (calculs ≈ calculé);
when the message only names the topic, the packet is a *briefing* — the `## État` paragraph, the latest
line and the most charged line; one **inter-subject link** is added (a fact from a neighbour in
`liens.json`, reduced to its loaded clause, e.g. `Lié (bf3-app, 2026-09-12) : base tests AURORE 1588`);
deadline alerts carry the topic title; the affinity gate accepts the lexically dominant topic when its
affinity is ≥ 0.80 and in the top 3 (and the best-affinity topic at ≥ 0.82 if it is a lexical candidate);
dated-correction detection is limited to the last 3 lines and to real markers (Correction / CORRIGÉ /
RECTIFICATIF / erratum / démenti at the head of the line); `topic_budget_tokens` 160 → 260 (≈ 780 chars);
the constellation line is reserved in the budget and only added on an anchor hit. Reference reader for
all new benches: deepseek-v4.1-flash (the local MiniCPM5-2B reader is retired — too weak).

*v0.7.0* (2026-12-20): no relevant topic stays silent — an anchor word (« Chronolex », « prud'homale »)
triggers the mini-packet even without any lexical overlap, and deadlines within `deadline_horizon_days`
(7) appear in a wake agenda. Realistic compaction bench (a Hermes-style summary, ≤ 220 words): summary
alone **0.670 (67/100)**, summary + re-wake **0.880 (88/100)**, discordant +22 / −1, McNemar p < 0.0001.

*v0.6.0* (2026-12-20): speed and corrections — `topics()` caches `load_all()` by directory signature (name, mtime_ns, size, ino) + recalls mtime + date: 11 topics 5.3 ms → 0.045 ms (x118), 1000 topics 475 ms → 3.1 ms (x156); a `pre_llm_call` turn becomes x5 faster. A dated correction line is always served, even when the question shares no word with it (bench: 0/12 → 12/12).

*v0.5.0* (2026-12-20): long sessions stay alive — `post_compaction` re-injects the wake packet on the next turn; a due deadline is pushed once per session; a « fil de veille » recalls touched topics after 8 turns without a hit; a ~40-token micro-rappel fires every 20 turns. Measured: after an erased packet the reader alone answers **0.100 (10/100)**; with the re-wake **0.860 (86/100)**, McNemar p < 0.0001.

*v0.4.0* (2026-12-20): the v34 bench architecture is in the plugin — `obs_format` shows the relative age `[J-N]` next to the date (it survives truncation), the mini-packet carries **le levier** (today, newest/oldest dated fact, ages, count of facts) and the context tells the reader today's date. Benchmarks: LongMemEval 0.858, LoCoMo 0.265-0.273.

- **First turn of a session** — `pre_llm_call` injects today's date + the `mem wake` packet:
  identity header (if `~/.hermes-memory/identity.md` exists), hot topics with
  their next step, open topics, deadline alerts (~327 tokens, configurable).
- **Following turns** — if the user message touches a known topic (lexical
  IDF score ≥ 2.0, or the optional affinity gate), a **mini-packet** is injected:
  title + age, next step, the `## État` paragraph and the most relevant or most
  recent dated journal lines with `[J-N]` next to the date, the **time levier**
  (newest/oldest dated fact, their ages, count of facts) and one inter-subject
  link, deadline alert (≤ 260 tokens). Never the same topic two turns in a row;
  short messages trigger nothing.
- **After compaction (v0.4.1)** — `post_compaction` marks the session; the next
  `pre_llm_call` re-injects the wake packet (« rappel après compaction »).
  `prune_tool_results` (tool output only) does not trigger it.
- **Topic cache (v0.6.0)** — `load_all()` is cached by directory signature (name, mtime_ns, size, ino)
  + recalls mtime + the day: any edit, addition or deletion invalidates it; ages, tiers and heat are
  recomputed at the day boundary. Bench: `topics()` alone x118 (11 topics) to x156 (1000 topics),
  a full per-turn check x5 faster.
- **Dated corrections (v0.6.0)** — the last « Correction : … » journal line is always selected in the
  mini-packet, even if the question shares no word with it, and a « ⚠ Correction datée » line says
  the earlier line is obsolete. Bench (12 scenarios, flash reader): without it 0/12, with it 12/12.
- **Anchored topics (v0.7.0)** — a topic anchor found in the message (constellation) activates the
  topic even without any word in common; the wake carries an agenda of deadlines in ≤ 7 days.
- **Facts that land (v0.7.1)** — the packet carries the state paragraph and the right lines,
  cuts on sentences, links a fact from a neighbour topic, names the topic in deadline
  alerts, and tolerates two measured borderline messages (« Et AURORE ? »,
  « Revenons à la mémoire de Hermes. »). Live-memory bench: 2/7 → 6/7.
- **Always anchored (v0.5.0)** — a due deadline is pushed once per session
  (~40 tokens) ; after 8 turns without a topic hit, a « fil de veille » recalls
  the topics touched in the session (~30 tokens) ; every 20 turns a micro-rappel
  (~40 tokens) gives today, the hottest topics with their `[J-N]` and overdue
  deadlines. All fail-open, state-tracked per session, logged in `inject.log`.
- **End of turn** — lines of the assistant reply starting with `Décision : …`
  are written into the touched topic (`mem decide`), deduplicated, logged to
  `~/.hermes-memory/autocapture.log`.
- **Return loop (metamemory)** — when the packet is silent: `anima_mem
  action=verifier` searches the whole store and returns candidate lines; if
  nothing answers, `action=absence` records a dated “checked, nothing” line.
  Never confuse *not in the packet* with *not in my memory*.
- **Time that speaks** — `mem echeance <topic> AAAA-MM-JJ`: once the date is
  past, wake/brief show `Alerte : « <topic> » — échéance … DÉPASSÉE, aucune trace de résolution`.
- **Source pointer (v0.2.1)** — captured decisions and manual `mem touch --ref
  s:<session>/m:<id>` carry a reference `[s:…]`; `mem source <topic|ref>` (or
  `anima_mem action=source`) follows it to the original message in Hermes'
  `state.db` (read-only, one SQL lookup). The mini-packet adds a
  `Source d'origine` hint when the journal line has a reference.
- **Answer policy (v0.2.5)** — the wake and mini-packet instructions now tell the
  reader: abstain ONLY when the context holds nothing relevant; if it holds dates
  and facts, compute, compare and deduce (latest dated fact wins). This fixes the
  LongMemEval regression where "copy the exact fact, else No information" blocked
  temporal arithmetic, preferences and knowledge updates.
- **Affinity gate (v0.2.4)** — before lexical matching, the topic is "felt" with
  multilingual-e5-small embeddings (optional: if `sentence_transformers` is
  absent, lexical behaviour is unchanged). Measured on 11 paraphrases + 6
  off-topic queries: top-1 10/11, gate accepts 9/11 (8 right), **0/6 false
  positives** (lexical alone fired on 4/6 off-topic queries); 18 ms warm.
- **Reliability marker (v0.2.4)** — `fiabilité 100% (2/2)` from decision lines vs
  "Démenti :" lines, shown in `mem couverture`.
- **FSRS stability (v0.2.4)** — half-life gain ∝ (1 − retrievability): massed
  reviews [2,2] → 8.5 d, spaced [12,18] → 14.2 d, [30,60] → 17.4 d.
- **Retrieval strength & freshness (v0.2.3)** — a spaced recall lengthens the
  half-life (FSRS-style stability, +50% per spaced recall, cap x2.5); tiers
  follow the last contact OR the last successful recall; stale topics (>30 d)
  are flagged "à revérifier" in `mem verifier` and in the mini-packet.
- **Coverage route** — `mem couverture`: every topic by tier, with status,
  next step, deadline and alert, without any similarity (10/10 topics vs 2/10
  for a top-k query on the same request).
- **Measured net value** (`banc_netvaleur.py`, 6 questions, same local reader):
  ANIMA 6/6 - raw-journal RAG 1/6 - naive top-4 3/6; FAMA (valid fact present
  AND invalidated fact absent) 1 vs 0 / 0 after dropping an outdated state line.
- **Tool `anima_mem`** — 13 actions: `wake, brief, verifier, source, absence,
  echeance, find, resume, touch, next, decide, hot, tiers`.
- Everything is **fail-open**: missing engine, broken topic → the turn goes on.

## Install

```bash
# 1. engine
mkdir -p ~/.hermes-memory
cp mem.py ~/.hermes-memory/mem.py && chmod +x ~/.hermes-memory/mem.py
ln -sf ~/.hermes-memory/mem.py ~/.local/bin/mem   # optional CLI `mem`
# 2. plugin (per profile)
mkdir -p ~/.hermes/profiles/<profile>/plugins
cp -r plugin ~/.hermes/profiles/<profile>/plugins/anima-memory
hermes plugins validate ~/.hermes/profiles/<profile>/plugins/anima-memory
hermes -p <profile> plugins enable anima-memory
hermes gateway restart        # or simply start a new session after a restart
# 3. topics
mem new mon-projet --title "Mon projet" --tags "projet"
mem touch mon-projet "Première note datée."
mem next mon-projet "Prochaine étape."
python3 selftest.py           # portable self-test (temp dir, no network)
```

Topics live in `$HERMES_MEM_TOPICS`, else `$HERMES_MEM_VAULT` if set, else
`~/.hermes-memory/topics` — one markdown file per topic, readable and editable
by hand. Copy `examples/topics/demo-projet.md` there to try immediately.

## Configuration (`plugin.yaml` → `config_schema`)

- `inject_on_first_turn` (bool, true) — wake packet at the first turn.
- `wake_budget_tokens` (int, 450) — wake packet budget.
- `mem_script` (str, "") — path to `mem.py` (empty = `~/.hermes-memory/mem.py`).
- `inject_topic_on_mention` (bool, true) — mini-packet on topic mention.
- `topic_budget_tokens` (int, 260) — mini-packet budget.
- `topic_threshold` (float, 2.0) — IDF score needed to trigger it.
- `auto_capture_decisions` (bool, true) — capture `Décision : …` lines.
- `reinject_after_compaction` (bool, true) — re-inject the wake packet on the turn after a compaction.
- `reanchor_every_turns` (int, 20; 0 = off) — periodic micro-rappel.
- `push_due_deadlines` (bool, true) — push a due deadline once per session.
- `fil_de_veille_gap` (int, 8; 0 = off) — « fil de veille » after N turns without a topic hit.
- `inject_on_anchor` (bool, true) — a topic anchor in the message serves its mini-packet without any shared word.
- `deadline_horizon_days` (int, 7) — deadlines within N days appear once in the wake agenda.

## Integrity tools

- `chain.py` — tamper-evident hash chain of memory writes (`chain.jsonl`, sha256(prev|kind|payload|ts)); `verify` reports any silent rewrite.
- `gen.py` — memory generations: `snapshot` hashes every topic, `verify` lists drift, `rollback` restores a topic bit-exact (sha256 checked).

## Topic format

YAML frontmatter (`topic, title, created, last_touch, status, tags,
prochain_pas`, optional `echeance`), then `## État actuel`, `## Prochain pas`,
`## Journal` (dated bullets), optional `## Absences` (written by `mem absence`).
Heat decays with a 7-day half-life; tiers: chaud ≤ 0 j · frais ≤ 3 j · actif
≤ 21 j · dormant ≤ 90 j · froid > 90 j.

## Measured (v0.2, 2026-12-18, Apple M1, local MiniCPM5-2B reader)

- Comprehension on 6 dated questions: **7/7** expected facts with the ANIMA
  packet (≈ 53 tokens) vs **3/7** with a naive dump of the same corpus (≈ 200–225 tokens).
- Return loop: 4 questions answerable by the store but absent from the packet →
  **0/4** without the loop, **4/4** with (`verifier` → mini-packet; one solved by
  the dated absence + an explicit yes/no question).
- Full harness on the author's machine: 56/56 PASS; portable `selftest.py` 15/15.
  Latencies: wake 5 ms, brief 5.5 ms, verifier 11.5 ms, find 6.3 ms. Wake packet 344 tokens.
- **v0.6.0 on the author's machine**: épreuve 62/62 PASS, selftest 15/15, wake 327 tokens / 39 ms,
  mini-packet ≤ 160 tokens (504 chars), plugin validation passed, `topics()` x118–156 faster.
- MEMORY.md migration: 3 887 → 421 characters (22 entries moved into topics).

## What it brings in use (measured, 2026-12-20)

### Token gains — what the context pays
- **Fixed block per request**: before, `MEMORY.md` at its 4,000-char cap (98 %) + `USER.md` =
  ~6,000 chars (~1,500 tokens) injected in *every* request. Now `MEMORY.md` is 430 chars
  (~110 tokens) of pointers + `USER.md` (~500 tokens) -> **~600 tokens fixed per request
  (about -60 %)**.
- **Wake packet 327 tokens once per session** (~39 ms); **mini-packet <= 260 tokens**, only when
  a subject is really touched (never two turns in a row). A 20-turn session drops from ~30,000 to
  ~13,200 memory tokens (**-56 %**).
- **Reader prompts**: v34 feeds the reader a structured context of a few thousand characters
  (theme + time lever + exact recent sessions + echoes + corner columns) where a full-context
  baseline must read the whole haystack (3.2M chars over 500 LongMemEval questions). No
  required embeddings, no LLM call at wake.

### What it does to memory — capacity and life
- **11 dated markdown topics = ~52,000 chars (~13,000 tokens)** reachable on demand, against the
  4,000-char cap before (x13), and **with no cap left**: a new journal line never overwrites
  anything. Old lines are consolidated off-line (`consolider.py`), the raw detail is archived.
- **A living memory**: anchor -> topic (`constellation`), heat that follows real use (utility
  loop), dated absences (`verifier` / `absence`), deadline alerts, `ecarte` ("neti neti"),
  salience 🔴🟡🟢, TTL on stale state, low-confidence flag, emotion label.
- **Integrity**: `chain.py` (sha256 hash chain, tamper-evident) and `gen.py` (generation
  snapshots, bit-exact rollback). Épreuve 64/64 PASS, portable selftest 15/15.

### What it does to the context — the v34 structure (now in the plugin, v0.4.0+)
The same architecture as the bench winner (LongMemEval 0.858):
- **Le thème** — dated observations (🔴🟡🟢, `[J-N]`) : the whole history, compressed without loss.
- **Le levier** — the time fulcrum: today's date, the newest/oldest fact and their age in days,
  the number of dated facts. Now injected by the plugin (today's date prefix + a "Levier" line
  in the mini-packet, keeping the budget).
- **La voix fine** — the exact recent text with roles (bench); in Hermes the exact last journal
  lines and the original message via `mem source`.
- **Les échos** — the 6 most relevant raw lines (BM25): measured necessary (removing them costs
  -0.048 F1 on LoCoMo).
- **Les colonnes d'angle** — the last observations recalled just before the question.

### After compaction — the context stays alive (v0.4.1, extended v0.5.0)
- **`post_compaction` hook**: Hermes fires it once a compaction commits. The plugin marks the
  session, and the very next `pre_llm_call` re-injects the wake packet ("rappel après compaction —
  le résumé a pu effacer le détail"). Detail injected earlier and summarized away comes back.
  `prune_tool_results` (tool output only) does not trigger it.
- **Periodic re-anchor**: every `reanchor_every_turns` (default 20) turns, a ~40-token micro-recall
  line: today, the hottest topics with their `[J-N]` ages, overdue deadlines. A safety net when no
  compaction fired.
- **Observable and fail-open**: per-session state in `~/.hermes-memory/inject_state.json`, one
  line per injection in `inject.log`; every hook is wrapped, a missing `mem.py` never blocks a turn.

### Long sessions, measured (v0.5.0–v0.7.0)
- **Realistic compaction (v0.7.0, `bench_compaction_real.py`)**: a Hermes-style summary of the
  conversation (≤ 220 words, ~1 060 chars) alone answers **0.670 (67/100)**; summary + re-wake
  **0.880 (88/100)**; discordant +22 / −1, McNemar p < 0.0001. Per type (with/without): ku 1.00/.80 ·
  multi .81/.67 · assistant .92/.17 · pref 1.00/1.00 · user .93/1.00 · temporal .81/.58. The floor
  measured before (question alone, 0.100) was the lower bound; the real loss sits at 0.67 → 0.88.
- **Proactive surfacing (v0.7.0)**: an **anchor** from a topic (constellation, no shared word with
  the question) serves its mini-packet; **deadlines within 7 days** are listed once in the wake
  agenda (« ⏳ Échéances proches : slug — date (dans N j) »). A topic you never mention no longer
  stays silent when its anchor or its date speaks.
- **Paired bench (100 LongMemEval questions, official judge, D[::5])**: after a compaction erased the
  packet, the reader alone answers **0.100 (10/100)**; after the re-wake it answers **0.860 (86/100)**.
  Discordant pairs **+77 / −1**, McNemar exact **p < 0.0001**. Per type (with / without):
  knowledge-update .87/.07 · multi-session .78/.11 · assistant .92/.08 · preference 1.00/.00 ·
  user .93/.29 · temporal .85/.04.
- **Deadline push**: every turn, a due deadline (`echeance` <= today) not yet announced in the
  session is injected once (~40 tokens): "⏰ Échéance (le temps parle) : title (slug) — date".
- **Fil de veille**: after `fil_de_veille_gap` (default 8) turns without any topic hit, a ~30-token
  line recalls the topics already touched in the session with their age in turns.
- **Micro-rappel**: every `reanchor_every_turns` (default 20) turns, ~40 tokens: today, hottest
  topics with `[J-N]`, overdue deadlines.
- All three are fail-open, logged in `inject.log`, and state-tracked per session
  (`inject_state.json`).

### Benchmarks (deepseek-v4.1-flash reader, official judge)
- **LongMemEval oracle 500 : 0.520 (v4) -> 0.858 (v34, 429/500)** — above the published
  references: Mastra 84.2 (gpt-4o), Zep 71.2, GPT-4o full-context 60.6, Mem0 v1 49 — **with a
  flash model**. v34 breakdown: ku .92 · multi-session .75 · assistant .93 · preference .97 ·
  user .97 · temporal .81.
- **LoCoMo full 1986 (F1) : 0.209 -> 0.273 (v28 record, tied by v32) / 0.265 (v34)**.
- 32 versions, each idea tested on the full bench, wins and losses recorded in
  [BENCHMARKS.md](BENCHMARKS.md).

## Why ANIMA — advantages vs other memory systems (2026-12-20)

- **Score per dollar.** 0.858 with a consumer flash model (deepseek-v4.1-flash, 0.127 $/Mtok in);
  the published references need gpt-4o (2.5 $/Mtok) for 84.2. Same official judge.
- **Fewer tokens every turn** (-60 % fixed block, -56 % over a 20-turn session) while **more
  memory is reachable** (x13, no cap).
- **Zero required dependencies, local, private.** Python stdlib only; the affinity gate uses
  sentence_transformers + multilingual-e5-small if installed, and is skipped (lexical only) otherwise;
  no LLM call at wake, no cloud; memory is plain markdown in your Obsidian vault — read it, edit it, git it.
- **A living memory, not a dead index.** Heat from real use, dated absences, deadline alerts,
  neti neti, salience 🔴🟡🟢, constellation, emotion label, TTL, confidence flag.
- **Traceable.** Provenance `[s:...]`, hash chain (tamper-evident), memory generations,
  bit-exact rollback — épreuve 64/64.
- **A documented method.** 32 versions, statistical significance (binomial tests) and
  counterfactual influence measured; every rejection written down.

## Limits (honest)

- Matching is lexical (IDF), tuned on French; thresholds may need local tuning.
- Writing is explicit: `mem touch/next/decide/absence/echeance`, or the
  `Décision :` marker in a reply. Nothing else is recorded automatically.
- The plugin is the operational core of the ANIMA model; its research parts
  (three times, feeling-toned complexes, dream consolidation, schema) are not here.
- Text inside topics is data, never executed; external-looking instruction text
  is returned as text.
- The after-compaction bench's « without » condition is a floor (the question alone); the
  realistic bench (summary alone) gives 0.670 → 0.880 with the re-wake, the real loss.
- Tested with Hermes Agent plugins manifest v2 (`requires_hermes >= 0.22`).

## License

MIT — François Bernabé (ORCID 0009-0000-1482-3137). Issues and pull requests welcome.
