> **This is the Python prototype (v0.2.6). The project continues as [ANIMA Studio](https://github.com/MrFelt0385/anima-studio) — Rust core, CLI, desktop app and reproducible bench.**
>
> **Le projet continue sous le nom d'[ANIMA Studio](https://github.com/MrFelt0385/anima-studio) (cœur Rust, CLI, application Tauri, banc reproductible).** Ce dépôt reste l'archive du prototype Python et du journal de recherche.

# anima-memory

**Dated, self-pruning memory for Hermes Agent.** Each subject lives in one markdown file in your
vault and enters the conversation only when it matters — a wake packet at the first turn, a
mini-packet when your message touches a subject, a deadline alert when time has passed.

No LLM call, no cloud, no required dependency: the engine is Python 3.10+ standard library only
(embeddings are optional). Your memory stays plain markdown: read it, edit it, version it.

[Landing page](https://mrfelt0385.github.io/anima-memory/) · [Benchmarks](BENCHMARKS.md) ·
[Bench scripts](bench/README.md) · [Changelog](CHANGELOG.md)

## Results at a glance

| What | Number |
|---|---|
| LongMemEval **oracle subset** 500 — bench pipeline, official judge, flash reader | **0.858** (429/500) |
| LongMemEval **S — full haystack** 500 — simple BM25+dates pipeline (not v34) | **0.472** (236/500) |
| Compaction: summary alone → summary + re-wake | 0.670 → **0.880** (p < 0.0001) |
| Live-memory comprehension (6 dated questions, 7 facts) | **6/7** — raw-journal RAG: 2/7 |
| Store growth: 11 → 132 subjects over 12 months | **6/7**, 4/4 triggers, 0/6 off-topic |
| Context cost | **~615 fixed tokens/request (−58 %)** · wake 327 · mini-packet ≤ 260 |
| Reachable memory | **~52,000 chars** in 11 subjects (was a 4,000-char cap) — no cap |
| Tests | **64/64** · portable selftest 15/15 |

**Scope of the 0.858.** Measured on the LongMemEval *oracle* subset (the haystack holds only the
gold evidence sessions), with the research pipeline in `bench/` (v34: dated observation log + last
session raw + BM25 lines + time lever). The plugin shipped here implements the retrieval-and-packets
side, measured on the live-memory bench above (6/7) — it does **not** run that pipeline. Published
LongMemEval numbers for other systems (Mastra 84.2 gpt-4o / 94.87 gpt-5-mini, Zep 71.2, GPT-4o
full-context 60.6, Mem0 v1 49) are full-haystack numbers. Our first full-haystack run (simple
BM25+dates pipeline, no observations) scores **0.472** — in the Mem0 range; the v34 pipeline has
not been measured on the full haystack yet.

## What the model actually sees

Once, at the first turn of a session: the wake packet (~330 tokens) — hottest subjects with their
next step, open subjects, overdue deadlines. Then, only when your message touches a subject, a
mini-packet (≤ 260 tokens), never the same subject two turns in a row. Real output on the demo
subject:

```text
MÉMOIRE (sujet touché, anima-memory) — aujourd'hui 2026-12-20 :
[demo-projet] Démo — suivi d'un projet (frais, il y a 2 j)
Alerte : « Démo — suivi d'un projet » — échéance 2026-01-15 DÉPASSÉE, aucune trace de résolution
Prochain pas : Livrer la version 1
- 2026-12-18 [J-2] 🟢 Déploiement reporté au 2026-01-15, décidé avec l'équipe.
Le levier : dernier fait 2026-12-18 (J-2) · premier 2026-12-18 (J-2) · 2 faits
Règle : abstiens-toi seulement si rien de pertinent ici ; sinon calcule/déduis à partir des dates (le fait le plus récent l'emporte).
```

*(labels are French — the author's language; values are free text in any language.)* Reading it:
subject and age (`frais, il y a 2 j`), a deadline alert naming the subject, the next step, the
dated line that answers (`[J-2]` = two days ago), the **time lever** (newest and oldest dated
fact, their ages, count of facts), and the answer policy: abstain only when nothing relevant is
here — with dates and facts, compute, compare, deduce; the latest dated fact wins.

## Quick start

```bash
# 1. engine
mkdir -p ~/.hermes-memory
cp mem.py ~/.hermes-memory/mem.py && chmod +x ~/.hermes-memory/mem.py
ln -sf ~/.hermes-memory/mem.py ~/.local/bin/mem            # optional CLI
# 2. plugin (per Hermes profile)
mkdir -p ~/.hermes/profiles/<profile>/plugins
cp -r plugin ~/.hermes/profiles/<profile>/plugins/anima-memory
hermes plugins validate ~/.hermes/profiles/<profile>/plugins/anima-memory
hermes -p <profile> plugins enable anima-memory
hermes gateway restart                                      # or start a new session
# 3. a first subject (or copy examples/topics/demo-projet.md)
mem new demo-projet --title "Demo project"
mem touch demo-projet "Deployment moved to 2026-01-15, agreed with the team."
mem next demo-projet "Ship version 1."
python3 selftest.py                                         # 15/15, temp dir, no network
```

Subjects live in `$HERMES_MEM_TOPICS`, else `$HERMES_MEM_VAULT` if set (a directory of markdown),
else `~/.hermes-memory/topics` — one markdown file per subject, readable and editable by hand.

## How it works

- **First turn** — `pre_llm_call` injects today's date and the wake packet: hot subjects with
  their next step, open subjects, deadline alerts, identity header if `identity.md` exists
  (~330 tokens, `wake_budget_tokens` 450).
- **Subject touched** — a lexical IDF match (score ≥ 2.0) or the optional embedding affinity gate
  triggers a mini-packet: title and age, next step, `## État actuel` paragraph, the journal lines
  that answer, the time lever, one link to a neighbour subject, deadline alert. Never two turns in
  a row; short messages trigger nothing.
- **Anchor** — a keyword from a subject (a proper noun, a project name) triggers its mini-packet
  even with no shared word; deadlines within 7 days are listed once in the wake agenda.
- **After compaction** — `post_compaction` marks the session and the next turn re-injects the
  wake packet; every 20 turns a ~40-token micro-recall keeps the thread alive.
- **Return loop (metamemory)** — when the packet is silent, `anima_mem action=verifier` searches
  the whole store and returns candidate lines; if nothing answers, `action=absence` records a
  dated “checked, nothing”. Never confuse *not in the packet* with *not in memory*.
- **Time that speaks** — `mem echeance <subject> YYYY-MM-DD`: once past, the alert names the
  subject (wake, brief, mini-packet) and states whether a resolution was recorded.
- **Dated corrections** — the latest `Correction : …` line is always served and flags the older
  line as obsolete (bench: 0/12 → 12/12).
- **Capture** — a reply line starting with `Décision : …` is written to the touched subject
  (`mem decide`), deduplicated, with an optional source pointer.
- **Tool** — `anima_mem` exposes 13 actions: `wake, brief, verifier, source, absence, echeance,
  find, resume, touch, next, decide, hot, tiers`.
- Everything is **fail-open**: a missing engine or a broken subject never blocks a turn.

## Traceability and integrity

Where the memory earns trust:

- **Every fact is dated** and shown with its age (`[J-N]`), so “the latest dated fact wins” is
  computed, not guessed.
- **Provenance** — `mem touch <subject> "note" --ref s:<session>/m:<id>` stores a `[s:…]` pointer;
  `mem source <ref>` follows it to the original message in Hermes' `state.db` (read-only, one SQL
  lookup). The mini-packet adds a `Source d'origine` hint when the line carries one.
- **Tamper-evident writes** — `chain.py` keeps a sha256 hash chain of every memory write
  (`chain.jsonl`); `chain.py check` reports any silent rewrite.
- **Memory generations** — `gen.py snapshot` hashes every subject, `verify` lists drift,
  `rollback` restores a subject bit-exact (sha256 checked).
- **Dated absences** — a negative answer is a dated fact too (“checked on 2026-12-18: not found”),
  so memory knows what it does not know.
- **Reliability marker** — `fiabilité 100% (2/2)` counts `Décision :` lines against `Démenti :`
  lines (`mem couverture`).
- **32 versions, every win and loss recorded** — see [BENCHMARKS.md](BENCHMARKS.md).

## Results

- **LongMemEval oracle 500** (official judge, deepseek-v4.1-flash reader): 0.520 (v4) → **0.858**
  (v34, 429/500). Per type: knowledge-update .92 · multi-session .75 · assistant .93 ·
  preference .97 · user .97 · temporal .81.
- **LoCoMo full 1986** (F1): 0.209 (v4) → **0.273** (v28 record, tied by v32) · v34 0.265.
- **Compaction** (100 LongMemEval questions, paired): a Hermes-style summary (≤ 220 words) alone
  answers 0.670 (67/100); summary + re-wake **0.880** (88/100); discordant +22 / −1, McNemar
  p < 0.0001. After a total erasure: 0.100 → 0.860.
- **Growth bench** (v0.7.2): width — 11 → 132 subjects over 12 months of neutral synthetic
  distractors: 4/4 triggers, 0/6 off-topic triggers, 6/7 comprehension at every size, wake
  355 → 409 tokens, alerts kept with 60 open subjects. Depth — one subject living 3 → 48 months
  (17 → 240 journal lines): 6/7 throughout. After a write, embeddings refresh in 50–85 ms
  (incremental cache; was 1,539 ms at 132 subjects). Worst case — 12 months of near-identical
  cloned subjects — drops to 3/7.
- **Live-memory comprehension** (6 dated questions, 7 facts, flash reader): mini-packet **6/7**
  on the live store and 6/7 on a frozen corpus; the wake packet 2/7 (it is an index, not an
  answer); raw-journal RAG 2/7. Before the v0.7.1 fixes: 2/7.
- **Cache** `topics()` by directory signature: ×118 (11 subjects) to ×156 (1000 subjects).
- **Cost** — fixed block per request ~615 tokens (−58 % vs the old MEMORY.md + USER.md caps);
  wake 327 tokens once per session; mini-packet ≤ 260 tokens only when a subject is touched; a
  20-turn session falls from ~30,000 to ~13,200 memory tokens (−56 %).
- **Reach** — 11 dated subjects ≈ 52,000 chars (~13,000 tokens), ×13 the old 4,000-char cap — and
  no cap: a new journal line never overwrites anything. Old lines are consolidated off-line.

## Honest limits

- Matching is lexical (IDF), tuned on French; thresholds may need local tuning. A question that
  shares no word with the answering line is out of reach for a direct question (one of the 7 bench
  facts is like that).
- Writing is explicit (`mem touch / next / decide / absence / echeance`, or the `Décision :`
  marker in a reply). Nothing else is recorded automatically.
- Near-identical subjects dilute IDF and the affinity gate (stress row of the growth bench: 3/7).
- The plugin is the operational core of the ANIMA model; its research parts (three times,
  feeling-toned complexes, dream consolidation, schema) are not here.
- Text inside subjects is data, never executed; external-looking instruction text is returned as
  text.
- Tested with Hermes Agent plugin manifest v2 (`requires_hermes >= 0.22`).

## Configuration (`plugin.yaml` → `config_schema`)

| Key | Default | Effect |
|---|---|---|
| `inject_on_first_turn` | true | wake packet at the first turn |
| `wake_budget_tokens` | 450 | wake packet budget |
| `mem_script` | `""` | path to `mem.py` (empty = `~/.hermes-memory/mem.py`) |
| `inject_topic_on_mention` | true | mini-packet on subject mention |
| `topic_budget_tokens` | 260 | mini-packet budget |
| `topic_threshold` | 2.0 | IDF score needed to trigger |
| `auto_capture_decisions` | true | capture `Décision : …` lines |
| `reinject_after_compaction` | true | re-inject the wake packet after a compaction |
| `reanchor_every_turns` | 20 | periodic micro-recall (0 = off) |
| `push_due_deadlines` | true | push a due deadline once per session |
| `fil_de_veille_gap` | 8 | recall touched subjects after N turns without a hit (0 = off) |
| `inject_on_anchor` | true | anchor in the message serves the mini-packet without shared words |
| `deadline_horizon_days` | 7 | deadlines within N days appear once in the wake agenda |

## Subject format

YAML frontmatter (`topic, title, created, last_touch, status, tags, prochain_pas`, optional
`echeance`), then `## État actuel`, `## Prochain pas`, `## Journal` (dated bullets), optional
`## Absences`. Field names are French (the author's language); values are free text. Heat decays
with a 7-day half-life; tiers: hot ≤ 0 d · fresh ≤ 3 d · active ≤ 21 d · dormant ≤ 90 d · cold
> 90 d. Copy [examples/topics/demo-projet.md](examples/topics/demo-projet.md) to start.

## Repository map

```
mem.py, chain.py, gen.py    the engine (Python stdlib only)
plugin/                     the Hermes plugin (manifest v2)
examples/topics/            a demo subject to copy
selftest.py                 portable self-test (15 checks, temp dir, no network)
bench/                      the research harness (not needed to use ANIMA)
BENCHMARKS.md               every version, every win and loss
CHANGELOG.md                what changed, version by version
docs/                       the landing page
```

## License

MIT — François Bernabé (ORCID 0009-0000-1482-3137). Issues and pull requests welcome.
