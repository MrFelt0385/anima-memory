# Changelog

Version history of **anima-memory** (engine `mem.py` + Hermes plugin). Full scores and losses per
version: [BENCHMARKS.md](BENCHMARKS.md). Dates are 2026 (December) unless noted.

## v0.7.2

**It holds when the store grows over months.** Stem match at 5 letters from both sides
(`calculs` ≈ `calculé`, `seuils` ≈ `seuil`); a long journal line is condensed to its head clause
plus the clauses holding a query word; the `## État` paragraph keeps a 200-char floor inside the
budget (junk blocks are dropped before it); the wake budget is paid first on the subject lists,
never on deadline alerts; the embedding cache is incremental (one write re-encodes one subject);
the affinity gate accepts an unambiguous lexical hit (score ≥ 5, 1.5× the runner-up, affinity
≥ 0.77). Growth bench: 11 → 132 subjects, 6/7 comprehension, 4/4 triggers, 0/6 off-topic; a
subject of 240 lines (48 months) still answers 6/7.

## v0.7.1

**The packet carries the facts.** Cuts land on a sentence or clause boundary (never mid-word or on
an em dash); journal lines are selected by IDF over the subject's own lines plus a 6-letter stem
match; when the message only names the subject, the packet is a *briefing* — the `## État`
paragraph, the latest line and the most charged line; one **inter-subject link** is added (a fact
from a neighbour in `liens.json`, reduced to its loaded clause); deadline alerts carry the subject
title; the affinity gate accepts the lexically dominant subject when its affinity is ≥ 0.80 and in
the top 3, or the best-affinity subject at ≥ 0.82 if it is a lexical candidate; dated-correction
detection is limited to the last 3 lines and to real markers (`Correction` / `CORRIGÉ` /
`RECTIFICATIF` / `erratum` / `démenti` at the head of the line); `topic_budget_tokens` 160 → 260
(≈ 780 chars); the constellation line is reserved in the budget and only added on an anchor hit.
Reference reader for all new benches: deepseek-v4.1-flash (the local MiniCPM5-2B reader is
retired — too weak). Live-memory bench: 2/7 → 6/7.

## v0.7.0

No relevant subject stays silent — an anchor word triggers the mini-packet even without any
lexical overlap, and deadlines within `deadline_horizon_days` (7) appear in a wake agenda.
Realistic compaction bench (a Hermes-style summary, ≤ 220 words): summary alone **0.670
(67/100)**, summary + re-wake **0.880 (88/100)**, discordant +22 / −1, McNemar p < 0.0001.

## v0.6.0

Speed and corrections — `topics()` caches `load_all()` by directory signature (name, mtime_ns,
size, ino) + recalls mtime + date: 11 subjects 5.3 ms → 0.045 ms (×118), 1000 subjects 475 ms →
3.1 ms (×156); a `pre_llm_call` turn becomes ×5 faster. A dated correction line is always served,
even when the question shares no word with it (bench: 0/12 → 12/12).

## v0.5.0

Long sessions stay alive — `post_compaction` re-injects the wake packet on the next turn; a due
deadline is pushed once per session; a “fil de veille” recalls touched subjects after 8 turns
without a hit; a ~40-token micro-recall fires every 20 turns. Measured: after an erased packet the
reader alone answers **0.100 (10/100)**; with the re-wake **0.860 (86/100)**, McNemar p < 0.0001.

## v0.4.1

`post_compaction` hook: the turn after a compaction re-injects the wake packet (tool-output
pruning does not trigger it).

## v0.4.0

The v34 bench architecture is in the plugin — `obs_format` shows the relative age `[J-N]` next to
the date (it survives truncation), the mini-packet carries the **time lever** (today, newest and
oldest dated fact, ages, count of facts) and the context tells the reader today's date.
LongMemEval 0.858, LoCoMo 0.265–0.273.

## v0.2.x

- **v0.2.5** — answer policy: abstain ONLY when the context holds nothing relevant; if it holds
  dates and facts, compute, compare and deduce (latest dated fact wins).
- **v0.2.4** — affinity gate (optional multilingual-e5-small embeddings; top-1 10/11 on
  paraphrases, 0/6 false positives vs 4/6 for lexical alone); reliability marker (`fiabilité
  100% (2/2)`); FSRS-style stability (a spaced recall lengthens the half-life).
- **v0.2.3** — retrieval strength and freshness (tiers follow the last contact or last successful
  recall; stale subjects flagged “à revérifier”).
- **v0.2.1** — source pointer: decisions and `mem touch --ref s:<session>/m:<id>` carry `[s:…]`;
  `mem source` follows it to the original message in Hermes' `state.db` (read-only).
