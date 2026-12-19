# Benchmarks — ANIMA on public memory benches (2026-12-19)

Setting: **LongMemEval oracle 500** (official yes/no judge) and **LoCoMo full 1986** (token F1),
reader = deepseek-v4.1-flash (Nous API), same retrieval budget for every version.

## LongMemEval oracle 500 — global accuracy

| version | score | idea |
|---|---|---|
| v4 | 0.520 | dates + BM25 top-12 + direct answer |
| v5 | 0.528 | rare-term expansion |
| v6 | 0.542 | reader writes missing keywords (iterative query) |
| **v7** | **0.554** | + hour, user assertions authoritative, most-recent-wins |
| v8 | 0.558 | + decomposition/RRF/role boost/general knowledge (mixed, rejected) |
| v9 | 0.542 | decomposition alone (rejected) |
| v10 | 0.544 | role boost alone (rejected) |
| v11 | 0.574 | session hierarchy: 2 sessions x 4 best lines |
| v12 | 0.576 | + relative age labels, chronological order |
| v13 | 0.580 | router by question type (v7 for assistant, else v12) |
| v14 | 0.576 | index-first (LLM picks 3 session descriptors) — no gain |
| **v15** | **0.716** | observational memory: Observer compresses the haystack into dated observations (🔴 important / 🟡 maybe / 🟢 info), answer from observations alone |
| **v16** | **0.730** | bi-factor: observations (v15) + the 6 top BM25 lines |
| v17 | 0.720 | + Reflector, 3 dates, 2 blocks, 25-line influence selection (rejected) |
| **v18** | **0.722** | v16 + lossless compaction (dedupe, group by date, [J-N] vs question date) — best temporal 0.66 |

Best LongMemEval: **v16 — 0.730 (365/500)**
(ku .86 · multi .74 · assistant .43 · preference .83 · user .97 · temporal .62).

## LoCoMo 1986 — global F1

v4 0.209 · v5 0.214 · v6 0.237 · **v7 0.247** · v8 0.239 · v11 0.240 · v12 0.243 · v13 0.244 · v14 0.242 ·
v15 0.218 · **v16 0.264** · v17 0.252 · **v18 0.267**

Best LoCoMo: **v18 — 0.267** (cat1 .262 · cat2 .248 · cat3 .136 · cat4 .332 · cat5 .191).

## What the experiments say

- **Compression wins, pruning loses.** Compressing the whole history into dated
  observations (v15) beats any retrieval-only policy by +0.14 on LongMemEval;
  removing information (v17 Reflector + 25-line selection) costs back what it took.
- **The bi-factor is the best of both**: observations (whole picture) + 6 raw lines
  (exact detail) — best LongMemEval score (v16) and new LoCoMo record (v18).
- **Three dates** ([date of fact] + [J-N] relative to the question date) is the only
  v17 ingredient that helped (temporal 0.62 -> 0.66 on v18).

## Public references (as of 2026-12)

LongMemEval: Mem0 v1 49 % · GPT-4o full-context 60.6 % · **Zep 71.2 %** · Mastra 84.2 % (gpt-4o) / 94.87 % (gpt-5-mini).
ANIMA reaches **73.0 %** (v16) with a flash-class model — above Zep, below Mastra.
