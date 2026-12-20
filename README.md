# anima-memory — a human-inspired memory for Hermes Agent

A small Hermes plugin (manifest v2) + a stdlib-only memory engine (`mem.py`).
Memory stops being one static blob of notes: it becomes **dated markdown topics**
that enter the context **only when they matter** — a wake packet at the first
turn, a compact mini-packet when your message touches a known subject, a
**return loop** when the packet cannot answer (search the store, else record a
dated *absence*), and **deadline alerts** when time has passed.

No embeddings, no LLM, no cloud. Python 3.10+, standard library only.

## What it does

*v0.2.6* adds `emotion_label`, `constellation`, the utility loop (`response_uses_topic` -> `mem.record_recall`), the query-based mini-packet, the crc32 cache, the emotional-charge heat bonus and the `ecarte` (neti neti) line.

- **First turn of a session** — `pre_llm_call` injects the `mem wake` packet:
  identity header (if `~/.hermes-memory/identity.md` exists), hot topics with
  their next step, open topics, deadline alerts
  (~340 tokens, configurable).
- **Following turns** — if the user message touches a known topic (lexical
  IDF score ≥ 2.0), a **mini-packet** is injected: title, next step, two last
  journal lines, deadline alert (≤ 160 tokens). Never the same topic two turns
  in a row; short messages trigger nothing.
- **End of turn** — lines of the assistant reply starting with `Décision : …`
  are written into the touched topic (`mem decide`), deduplicated, logged to
  `~/.hermes-memory/autocapture.log`.
- **Return loop (metamemory)** — when the packet is silent: `anima_mem
  action=verifier` searches the whole store and returns candidate lines; if
  nothing answers, `action=absence` records a dated “checked, nothing” line.
  Never confuse *not in the packet* with *not in my memory*.
- **Time that speaks** — `mem echeance <topic> AAAA-MM-JJ`: once the date is
  past, wake/brief show `Alerte : … DÉPASSÉE, aucune trace de résolution`.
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
- `topic_budget_tokens` (int, 160) — mini-packet budget.
- `topic_threshold` (float, 2.0) — IDF score needed to trigger it.
- `auto_capture_decisions` (bool, true) — capture `Décision : …` lines.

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
  Latencies: wake 5 ms,
  brief 5.5 ms, verifier 11.5 ms, find 6.3 ms. Wake packet 344 tokens.
- MEMORY.md migration: 3 887 → 421 characters (22 entries moved into topics).

## What it brings in use (measured, 2026-12-19)

- **Less context spent, every turn.** Before: `MEMORY.md` filled to its 4,000-char
  cap (98 %) + `USER.md` = ~6,000 chars (~1,500 tokens) injected in *every*
  request, and a hard ceiling — you had to delete to add. After: `MEMORY.md` is
  420 chars (~105 tokens) of pointers + `USER.md` (~500 tokens) -> **~600 tokens
  fixed per request, about -60 %**, plus the **327-token wake packet once per
  session** and a **<=160-token mini-packet** when a subject is mentioned.
  A 20-turn session drops from ~30,000 to ~13,200 memory tokens (~-56 %).
- **28x more memory reachable.** The 11 dated topics of the store weigh
  113,857 chars (~28,500 tokens) available on demand, against 4,000 capped chars
  before — with no cap left: a new journal line never overwrites anything.
- **Memory that wakes on its own** — right topic at the right turn (anchor ->
  topic, `constellation` adds the most charged line), a return loop
  (`verifier` / `absence`), deadline alerts, `ecarte` ("Neti neti": the wake
  packet carries the last rejected/failed line so it is not re-tried), a heat
  score that follows real use (utility loop) and an emotion label (valence,
  arousal, stake, salience).
- **Public benchmarks (deepseek reader, oracle setting).** LongMemEval oracle
  500 questions: **0.520 -> 0.554** (v7; above Mem0 v1 49 %, below GPT-4o
  full-context 60.6 %, Zep 71.2 %, Mastra 84.2 %); LoCoMo 1986 questions:
  **F1 0.209 -> 0.247**. Gains from BM25, dates+time, iterative query expansion,
  user-assertions-authoritative and most-recent-wins.
- **Costs:** wake ~46 ms, lexical only (no embedding, no LLM call at wake).

## Benchmarks (2026-12-19)

LongMemEval oracle 500 (official judge, deepseek-v4.1-flash): **0.520 (v4) -> 0.734 (v19)**;
LoCoMo full 1986 (F1): **0.209 -> 0.267 (v18)**. The winning idea: **observational memory
bi-factor** — compress the history into dated observations (🔴🟡🟢) and add the top BM25
lines (v16), plus lossless compaction with a three-date model and the hour kept (v18/v19). Full table and
method: [BENCHMARKS.md](BENCHMARKS.md).

## Why ANIMA — advantages vs other memory systems (2026-12-19)

- **Fewer tokens, every turn.** `MEMORY.md` stays at ~420 chars (10 %) instead of its
  4,000-char cap: the fixed memory block drops from ~1,500 to ~600 tokens per request
  (-60 %). Wake packet = 327 tokens once per session, mini-packet <= 160 tokens.
  A 20-turn session: ~30,000 -> ~13,200 memory tokens (-56 %).
- **More long-term memory reachable.** 11 dated topics (~114,000 chars, ~28,500 tokens)
  available on demand vs 4,000 capped chars before (x28), with no cap left — a new
  journal line never overwrites anything. Old lines are consolidated off-line
  (`consolider.py`) and the original detail is archived.
- **A living memory, not a dead index.** Heat follows real use (utility loop), dated
  absences (`verifier`), deadline alerts, `ecarte` ("neti neti": what was rejected is
  visible so it is not retried), salience emoji 🔴🟡🟢, `constellation` (an anchor wakes
  the topic's core line), TTL on stale state, low-confidence flag.
- **Observational format + bi-factor.** Journal lines are served as dated observations
  with a priority emoji and relative age `[J-N]`, plus the 6 most relevant raw lines:
  whole picture + exact detail — the reason LongMemEval went 0.580 -> 0.730.
- **Zero dependencies, local, private.** Python stdlib only; no embeddings, no LLM call
  at wake, no cloud server; memory is plain markdown in your Obsidian vault (file over
  app) — you can read it, edit it, version it with git.
- **Traceable.** Provenance `[s:...]`, contradictions kept rather than overwritten,
  archives never deleted.
- **Benchmarks.** LongMemEval oracle 500: **0.734** (above Zep 71.2 %, GPT-4o
  full-context 60.6 %, Mem0 v1 49 %); LoCoMo 1986: **0.267 F1**.
- **LLM-Wiki structure (Karpathy).** `SCHEMA.md` (the librarian's contract), `lint.py`
  (stale / orphan / overdue checks), index + log + consolidation.

## Limits (honest)

- Matching is lexical (IDF), tuned on French; thresholds may need local tuning.
- Writing is explicit: `mem touch/next/decide/absence/echeance`, or the
  `Décision :` marker in a reply. Nothing else is recorded automatically.
- The plugin is the operational core of the ANIMA model; its research parts
  (three times, feeling-toned complexes, dream consolidation, schema) are not here.
- Text inside topics is data, never executed; external-looking instruction text
  is returned as text.
- Tested with Hermes Agent plugins manifest v2 (`requires_hermes >= 0.22`).

## License

MIT — François Bernabé (ORCID 0009-0000-1482-3137). Issues and pull requests welcome.
