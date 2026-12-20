# ANIMA — public benchmarks (research code)

This folder is the research harness behind the numbers in [BENCHMARKS.md](../BENCHMARKS.md).
It is **not** needed to use the plugin — the repo root (`mem.py`, `plugin/`) is the product.

## Datasets (not included — public)

Download the two public datasets and place them in this folder:

- **LongMemEval** — `oracle` split, 500 questions → `longmemeval_oracle.json`
- **LoCoMo** — `locomo10.json`

Both are public academic datasets (LongMemEval, ICLR 2025; LoCoMo, Snap 2024). They are not
committed here (≈ 18 MB) because they belong to their authors.

## Reader and judge

- Reader and judge: `deepseek/deepseek-v4.1-flash-1214` via the Nous API. The key is read at
  run time from `~/.hermes/auth.json` (`providers.nous`) — **no credential is in the code**.
  `pilote_v2_deepseek.py` exposes `BASE`, `KEY`, `MODEL`, `CTX`; `bench_v25.py` shows how to
  switch the model (one line: `_V.MODEL = ...`).
- LongMemEval uses the official yes/no judge prompt (`juge_longmemeval_officiel.py`).

## Files

- `bench_v14.py` … `bench_v34.py` — the LongMemEval + LoCoMo version chain: one file per idea
  tested (scores, wins and rejections in BENCHMARKS.md). **`bench_v34.py` is the reference**
  (LongMemEval 0.858 · LoCoMo 0.265). `bench_v35.py` = v34 with a mini reader (0.752).
- `bench_compaction.py` — the after-compaction paired bench (100 questions, with / without the
  re-wake, McNemar exact).
- `bench_compaction_real.py` — realistic compaction: a Hermes-style summary alone (0.670) vs summary
  + re-wake (0.880), paired, McNemar.
- `influence_cf.py` — counterfactual influence: 30 questions, drop one raw line at a time.
- `bench_cache.py` — topic-cache bench: `load_all()` at every message vs mtime/size/inode signature
  (11 / 200 / 1000 topics).
- `bench_correction.py` — dated-correction bench: 12 scenarios, old value vs “Correction : …” whose
  wording shares no word with the question (0/12 → 12/12 once the correction line is served).
- `banc_grossissement.py` — growth bench (v0.7.2): the store grows in width (11 → 132 subjects,
  neutral synthetic distractors) and in depth (one subject living 3 → 48 months, 17 → 240 journal
  lines); measures packet sizes, wake alerts, triggers, off-topic false triggers, comprehension,
  latencies and the incremental embedding cache. It reads your own store at runtime (no data in it).
- `pilote_lme.py`, `pilote_locomo*.py`, `retrieval.py`, `juge_*.py`, `config.py` — shared
  loaders, BM25, judges.
- `bench500_v4.py`, `bench500.py` — the v4 baseline (0.520) and early runs.
- `sonde_*.py`, `physarum*.py`, `semantic_entropy.py`, `*_logprobs.py` — exploratory probes,
  kept for the record (most were rejected; see BENCHMARKS.md).
- `*_sortie.txt` — raw outputs of the runs.

## Run

```bash
cd bench
python3 bench_v34.py             # full LongMemEval + LoCoMo run (flash reader, ~1–2 $)
python3 bench_compaction.py 100  # after-compaction paired bench
```

Python 3.10+ (stdlib for the bench itself; the official LME judge uses `openai` + `backoff`).

Note: a few probe scripts carry the author's machine path `/Users/you/...` — adapt it to yours.

## Not included — the live-memory harness

The live-memory comprehension numbers (v0.7.1 section of BENCHMARKS.md) come from the author's
private harness (`epreuve_anima.py`, `banc_v07_deepseek.py`): it replays the author's real dated
topics, so it is not published here. Every other bench cited above is in this folder.
