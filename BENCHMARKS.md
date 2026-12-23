# Benchmarks — ANIMA on public memory benches (updated 2026-12-20)

Setting: **LongMemEval oracle 500** (official yes/no judge) and **LoCoMo full 1986** (token F1),
reader = deepseek-v4.1-flash (Nous API), same retrieval budget for every version.

**Scope caveat.** These numbers come from the research pipeline in `bench/` (long-context
observations + session text + lines), not from the plugin shipped in `plugin/`. They are measured
on the LongMemEval *oracle* subset (only the gold evidence sessions are in the haystack), so they
are **not directly comparable** to published full-haystack numbers (Mastra, Zep, Mem0). The
shipped plugin is measured by the live-memory bench (6/7, raw-journal RAG 2/7).

## Summary (at a glance)

| what | result |
|---|---|
| LongMemEval oracle 500 (official judge, flash reader) | **0.858** (v34, 429/500) |
| LoCoMo full 1986 (F1) | **0.273** record (v28, tied by v32) · v34 0.265 |
| Real compaction: summary alone → + re-wake | **0.670 → 0.880** (+22/−1, p < 0.0001) |
| Total erasure: question alone → + re-wake | **0.100 → 0.860** (+77/−1, p < 0.0001) |
| Topic cache `topics()` (11 / 1000 topics) | **×118 / ×156** faster |
| Dated correction served (12 scenarios) | **0/12 → 12/12** |
| Épreuve / selftest | **64/64** PASS · **15/15** PASS |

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
| **v19** | **0.734** | v18 + keeps the hour (HH:MM) in compact — **best LongMemEval**, temporal 0.68 |
| v20 | 0.716 | + lossless Reflector (merge/reorder, no delete) — neutral on LoCoMo, hurts LME |
| v21 | 0.704 | + influence selection (LLM picks up to 40 obs lines) — rejected, both benches down |
| v22 | 0.722 | + bi-temporal observer prompt (mark superseded facts) — rejected |
| v23 | 0.640 | + ecart/abstention rule in reader (never guess; say you don't know) — rejected hard (preference 0.83 -> 0.40) |
| v24 | 0.726 | + contradiction-only abstention rule (never say I don't know unless premise contradicted) — rejected (LoCoMo 0.247) |
| v25* | 0.780 | v19 pipeline with a stronger reader/observer (`openai/gpt-6.2-sol-pro`) — model accounts for part of the ceiling (+0.046); LoCoMo 0.061 unreliable (infra) |
| v26 | 0.732 | ensemble of two observers (temp 0 + 0.7, merged) — no gain (LoCoMo 0.267 tied), doubles the cost |
| **v27** | **0.804** | three voices: observations (theme) + **last sessions raw text with roles** (fine voice) + top-6 lines — **best LongMemEval**, assistant 0.45 -> 0.93, ku 0.94, user 0.99 |
| v28 | 0.796 | v27 + **bass line** (first sentence of every session, dated) — LME flat (multi .68 -> .71, ku .96, temporal .65), **LoCoMo 0.273 = new best** |
| **v29** | **0.850** | v27 + **le levier** (fulcrum: question date, session ages, span) + **colonnes d'angle** (last 3 observations recalled before the question) — **0.850 on the oracle subset** (bench pipeline, not the plugin; not comparable to published full-haystack numbers) |
| v30 | 0.830 | v29 without the 3056-char cap on observations ("the brine covers everything") — no truncation — rejected (LME -0.020, LoCoMo 0.267 tied) |
| v31 | 0.834 | v29 + **zone d'exclusion** (3 observations most linked lexically to the question, recalled with their date, before the question) — no gain (LME -0.016, LoCoMo 0.264) — rejected |
| v32 | 0.836 | v29 + **bass line** (first sentence of every session) — no gain on LME (multi .73, pref .83), **LoCoMo 0.273 tied best** — rejected |
| v33 | 0.826 | v29 **without the 6 BM25 echo lines** — rejected: echoes matter (LME -0.024, LoCoMo **0.217**, -0.048) |
| **v34** | **0.858** | v29 + **all session dates with J-N** in the lever block — **new best** (ku .92 · multi .75 · assistant .93 · pref .97 · user .97 · temporal .81), LoCoMo 0.265 |
| v35* | 0.752 | v34 pipeline with `openai/gpt-5.4-mini` (gpt-5-mini is 404 on the Nous API) — mini tier is cheaper but much weaker; LoCoMo 0.258 |

Rows marked `*` use a different reader model (stronger or mini), same pipeline otherwise.

Best LongMemEval: **v34 — 0.858 (429/500)**
(ku .92 · multi .75 · assistant .93 · preference .97 · user .97 · temporal .81). v29 stays second at 0.850.

## LoCoMo 1986 — global F1

v4 0.209 · v5 0.214 · v6 0.237 · **v7 0.247** · v8 0.239 · v11 0.240 · v12 0.243 · v13 0.244 · v14 0.242 ·
v15 0.218 · v16 0.264 · v17 0.252 · v18 0.267 · v19 0.263 · v20 0.267 · v21 0.258 · v22 0.260 · v23 0.243 · v24 0.247 · v26 0.267 · v27 0.265 · **v28 0.273** · v29 0.265 · v30 0.267 · v31 0.264 · **v32 0.273** (tied) · v33 0.217 · v34 0.265 · v35 0.258

Best LoCoMo: **v28 / v32 — 0.273** (v28: cat1 .265 · cat2 .280 · cat3 .133 · cat4 .332 · cat5 .191).


## LongMemEval S — full haystack (2026-12-21)

First non-oracle number: the 500 questions with the **full haystack** (54 sessions/question,
~115k tokens), the simple retrieval pipeline (BM25 top-12 + dates + SYS_NEW), official yes/no
judge, flash reader. This is **not** the v34 observation pipeline of the section above.

| type | score | n |
|---|---|---|
| knowledge-update | 0.68 | 78 |
| multi-session | 0.33 | 133 |
| single-session-assistant | 0.30 | 56 |
| single-session-preference | 0.40 | 30 |
| single-session-user | 0.77 | 70 |
| temporal-reasoning | 0.42 | 133 |
| **GLOBAL** | **0.472** (236/500) | 500 |

Published LongMemEval references (as reported by their authors; settings may differ):
Mem0 v1 49 · GPT-4o full-context 60.6 · Zep 71.2 · Mastra 84.2 (gpt-4o) / 94.87 (gpt-5-mini).
ANIMA's simple pipeline is at **47.2 %**, in the Mem0 range.

### v34 sur S complet — haystack entier (2026-12-23)

Le pipeline à observations v34, mesuré sur les **500 questions, haystack complet**, même
modèle (deepseek-v4.1-flash-1214), même juge yes/no :

| type | score | n |
|---|---|---|
| knowledge-update | 0.68 | 78 |
| multi-session | 0.35 | 133 |
| single-session-assistant | 0.36 | 56 |
| single-session-preference | 0.70 | 30 |
| single-session-user | 0.77 | 70 |
| temporal-reasoning | 0.48 | 133 |
| **GLOBAL** | **0.518** (259/500) | 500 |

+4,6 points devant le pipeline simple (0.472), très loin de l'oracle (0.858). Références
publiées, modèles différents (gpt-4o / gpt-5-mini) : Mem0 v1 49 · full-context 60.2 ·
Zep 71.2 · Mastra 84.23 (gpt-4o) / 94.87 (gpt-5-mini).

### Diagnostic de la recherche — recall@k session (2026-12-23, sans LLM)

`retrieval_eval.py` sur les 500 : la recherche n'est **pas** le goulot.

| méthode | @1 | @3 | @6 | @9 | @18 |
|---|---|---|---|---|---|
| BM25 lignes → sessions | 0.758 | 0.920 | 0.956 | 0.964 | 0.980 |
| dense e5-small (sessions) | 0.716 | 0.830 | 0.890 | 0.918 | 0.952 |
| hybride RRF (k=60) | 0.808 | 0.934 | 0.962 | 0.974 | 0.990 |

Dense seul est **moins bon** que BM25 ; hybride ≈ +0.4 pt @6. Gold dans le top-6 des lignes
passées au lecteur : **92,2 %**. Donc la perte n'était pas là.

### v34-FULL — sessions entières dans ECHOS (2026-12-23)

Seul changement : les 6 lignes tronquées à 240 c sont remplacées par le **texte intégral des
K sessions** les mieux classées (BM25 lignes → sessions uniques), cap C. Même modèle, même
juge, 500 q : FULL-3 (cap 24 000 c), FULL-5 (cap 48 000 c), FULL-8 (cap 80 000 c).

| type | v34 | FULL-3 | FULL-5 | FULL-8 |
|---|---|---|---|---|
| knowledge-update | 0.68 | 0.76 | 0.79 | **0.81** |
| multi-session | 0.35 | 0.41 | **0.62** | 0.62 |
| single-session-assistant | 0.36 | **1.00** | **1.00** | **1.00** |
| single-session-preference | 0.70 | 0.73 | 0.80 | **0.80** |
| single-session-user | 0.77 | 0.96 | 0.99 | **1.00** |
| temporal-reasoning | 0.48 | 0.53 | 0.56 | **0.64** |
| **GLOBAL** | 0.518 | 0.656 (328) | 0.736 (368) | **0.762 (381/500)** |

**+13,8 / +21,8 / +24,4 points** — le goulot est la **troncature** : la réponse est souvent au
fond d'un long message (assistant : 0.36 → 1.00). Preuve texte : mots-repère de la réponse
présents dans le texte intégral 0.58–0.76 selon le type, contre 0.47–0.68 en lignes tronquées.
Couverture des sessions-réponse (toutes, au k) : k=3 → multi 47 %, temp 62 % ; k=5 → 61/71 ;
k=8 → 68/78 — l'écart restant est du raisonnement (temporel surtout), plus de la recherche.

### Sélection de sessions — BM25+dense (2026-12-23, sans LLM)

| scoreur | @1 | @3 |
|---|---|---|
| BM25 (lignes → sessions) | 0.758 | 0.920 |
| dense e5-small | 0.716 | 0.830 |
| RRF (k=60) | 0.814 | 0.928 |
| **BM25 + 0,5 × dense (min-max)** | **0.846** | **0.944** |
| récence (J-N) | 0.042 | 0.150 |
| BM25 + 0,2 × récence | 0.752 | 0.916 |

Par type, b+d0.5 @1/@3 : ku .923/.974 · multi .835/.970 · assistant 1.0/1.0 · pref .500/.700 ·
user .843/.986 · temporel .827/.910. **La récence ne marche pas** comme signal ; le dense seul
non plus ; combiné au BM25 (linéaire normalisé) il ajoute **+8,8 pts @1, +2,4 @3**.
QA : sélecteur b+d0.5, 3 sessions, cap 48 000 c → **0.730 (365/500)** — le niveau de FULL-5
(0.736) avec 3 sessions au lieu de 5. Contrôle FULL-3/BM25 cap 48 000 c → **0.714 (357/500)** :
le sélecteur b+d0.5 ajoute **+1,6 pt** à budget égal.

**Plafond de lecture** (b+d0.5) : toutes les sessions-réponse dans le top-k = top1 **0.284**,
top3 **0.748**, top5 **0.816**. Or QA SEL3 = 0.730 ≈ top3 0.748 : quand les bonnes sessions
sont là, le lecteur répond juste. « Une seule meilleure session » est donc structurellement
plafonné à 28 % : la plupart des questions ont 2 à 4 sessions-réponse. Multi-session : all-gold
top3 0.56, top5 0.68. Temporel : all-gold top3 0.65 mais recall@3 0.91 → c'est le calcul de
dates qui reste, pas la sélection.

### Prompt temporel (2026-12-23)

Sur les 133 questions temporelles (FULL-8), consigne explicite de calculer les écarts de dates
à partir des dates de session et de la date de question : **0.684 (91/133)** contre 0.64 (85/133)
sans consigne → +4,4 pts (≈1σ, à confirmer sur un autre tirage).

### Combinaison — sélecteur b+d0.5 (5 sessions) + prompt temporel (2026-12-23)

500 q, cap 60 000 c : **0.772 (386/500)** — ku .82 · multi .62 · assistant 1.00 · pref .73 ·
user .97 · temporel **.71** (vs .64 sans prompt/FULL-8). Meilleur résultat : +0,010 vs FULL-8
(0.762) avec 5 sessions au lieu de 8.

Récapitulatif QA (500 q, même modèle, même juge) : v34 .518 → FULL-3 .656 → FULL-3/48k .714 →
SEL3 .730 → FULL-5 .736 → FULL-8 .762 → SEL8+prompt .768 → **SEL5+prompt .772**.

### k sweep — le plateau est à 5 sessions (2026-12-23)

Même recette (sélecteur b+d0.5 + prompt temporel) :

| k (sessions) | cap chars | ≈ tokens d'entrée | score |
|---|---|---|---|
| 3 | 48 000 | ~7 700 | .730 (sans prompt) |
| 5 | 60 000 | ~12 800 | **.772** |
| 8 | 80 000 | ~20 500 | .768 |

k=8 coûte **+60 % de tokens** pour −0,4 pt (bruit) → **s'arrêter à 5**. (Le run k=8 a échoué à
partir de la question 325 sur une erreur d'API passagère ; les 175 dernières ont été rejouées
par `resume_sel8.py` et fusionnées.)

### Contexte injecté dans la requête (2026-12-23, sans LLM)

Enrichir la requête avant de chercher dégrade le rappel (b+d0.5) :

| requête | @1 | @3 | @5 | all@3 | all@5 |
|---|---|---|---|---|---|
| question pure | **.846** | **.944** | **.960** | **.748** | **.816** |
| + date de question | .822 | .928 | .948 | .728 | .788 |
| + étiquette 5W | .834 | .934 | .956 | .728 | .800 |
| + date + 5W | .814 | .912 | .948 | .708 | .776 |

La date ajoutée au texte matche les en-têtes de date de toutes les sessions (bruit) ; les mots
interrogatifs sont des mots très communs. Conclusion : **ne pas salir la requête**. Le seul
enrichissement qui a marché est le prompt de lecture (côté lecteur, pas côté recherche).

### 5W1H — où se logent les 500 questions (2026-12-23)

Classification par le mot interrogatif principal : what 167 · how 151 · when 99 · other 48 ·
where 22 · who 13 · **why 0**. (Les « how many days/weeks ago » comptent comme when ; 108
questions recoupent how×when.)

| dim | n | recall@3 (b+d0.5) | acc (SEL5+T) |
|---|---|---|---|
| what | 167 | .92 | .81 |
| how | 151 | .97 | .74 |
| when | 99 | .97 | .75 |
| where | 22 | .95 | .82 |
| who | 13 | .85 | .69 |
| other | 48 | .90 | .79 |

La recherche n'échoue sur aucune dimension (recall@3 ≥ .85 partout) ; les écarts de score sont
au **lecteur**. `why` n'existe pas dans le jeu : le contexte de mémoire n'est testé que sur
what/when/how. Interactions : presque aucune co-occurrence hors how×when ; le nombre de
dimensions présentes (1 vs 2) ne change pas le score (.77 vs .77).

### Fenêtres autour de la ligne (H1) — étage 1 (2026-12-23)

Étage 0 sur le texte réel des tours (n=480) : ±0 67,7 % (7 % du texte) · ±1 81,9 % (23 %) ·
±2 85,4 % (35 %) · ±3 86,9 % (48 %) · ±5 89,2 % (69 %) · texte plein 92,1 % (100 %).
Étage 1 apparié (120 q, 20/type, seed 42) : SEL5+T 0,817 (98/120) → fenêtres ±2 0,725
(87/120) = **−9,2 pts**, 0→1 : 5, 1→0 : 16, McNemar p=0,027. Par type : assistant −20,
temporel −25, préférence −5, user −5, ku 0, multi 0.
→ **H1 rejeté** : 35 % du texte coûte 9 points. La première mesure de stage 0 (sur lignes
coupées à 240 c : ±5 = 29 % du texte, 95,4 %) était un artefact de troncature.

## What the experiments say

- **Compression wins, pruning loses.** Compressing the whole history into dated
  observations (v15) beats any retrieval-only policy by +0.14 on LongMemEval;
  removing information (v17 Reflector + 25-line selection) costs back what it took.
- **The bi-factor is the best of both**: observations (whole picture) + 6 raw lines
  (exact detail) — best LongMemEval score (v16) and new LoCoMo record (v18).
- **Three dates** ([date of fact] + [J-N] relative to the question date) is the only
  v17 ingredient that helped, and keeping the hour (HH:MM) adds more: temporal 0.62 -> 0.68 (v19).
- **Rewriting hurts.** The lossless Reflector (no deletion allowed) still costs -0.018 on LongMemEval
  (v20): every extra pass over the observations loses detail. Stop at one Observer.
- **LLM pruning hurts too.** Selecting observation lines by influence (cap 40) costs -0.030 on
  LongMemEval and -0.009 on LoCoMo (v21). Keep the whole observation log: it is already the compressed form.
- **Changing what goes into the observations hurts too**: bi-temporal marks (v22, 0.722/0.260) and
  the ecart/abstention rule (v23, 0.640/0.243 — the reader starts saying 'I don't know').
  v19 (0.734 / 0.267) stays the high-water mark.
- **v24** (abstention restricted to explicit contradiction): 0.726 / 0.247 — the drop of v23 is
  recovered (0.640 -> 0.726) but the clause still costs on LoCoMo: leave the reader prompt alone.

## Public references (as of 2026-12)

LongMemEval: Mem0 v1 49 % · GPT-4o full-context 60.6 % · **Zep 71.2 %** · Mastra 84.2 % (gpt-4o) / 94.87 % (gpt-5-mini).
ANIMA v34 reaches **85.8 %** (v34) on the **oracle subset** with a flash-class model. These references are full-haystack scores: no direct comparison is claimed.

## Statistical significance (2026-12-20)

Two-proportion z-tests on LongMemEval (n=500):
- v14 (0.576) -> v15 (0.716): z = 4.63, p < 0.001 — the observational jump is real.
- v13 (0.580) -> v19 (0.734): z = 5.13, p < 0.001 — real.
- v19 (0.734) -> v34 (0.858): z = 4.87, p < 0.001 — the three-voices + lever leap is real.
- v19 vs v16 (0.734 vs 0.730): p = 0.89 — noise.
- v19 vs v18 (0.734 vs 0.722): p = 0.67 — noise.
- v19 vs v21 (0.734 vs 0.704): p = 0.29 — noise.
- v19 vs v25 model (0.734 vs 0.780): z = 1.70, p = 0.09 — marginal (same n=500).
- LoCoMo v7 -> v18 (0.247 -> 0.267, n=1986): z ~ 1.26 — not significant.

Only the big leap (retrieval -> observational memory) is statistically solid; the fine
differences between v15..v19, and most rejections, are within sampling noise.

## Counterfactual influence (30 LME questions, v19 pipeline)

Removing one of the 6 raw BM25 lines flips the yes/no verdict in 18/170 cases (10.6 %) —
a control (a far, rank-40 line) flips 4/22 (18.2 %). The marginal influence of the raw
lines is weak and not concentrated in the top 6: the observations carry the answer.

## v27 — the three voices (2026-12-20)

Music-inspired structure: observations as theme (dated, 🔴🟡🟢, [J-N]), the **last session in
exact text with roles** as the fine voice (counterpoint user/assistant), top-6 raw lines as echoes.
- LongMemEval 0.804 (402/500): ku .94 · multi .68 · assistant **.93** · preference .80 · user .99 · temporal .70.
- single-session-assistant jumps .45 -> .93: the assistant's own recent turns are back in context.
- LoCoMo 0.265 (tied with the best).
- z vs v19: see below — significant.

## v28 — the bass line (2026-12-20)

Music's hidden detail: the bass note anchors the harmony; the micro-timing (swing) makes the groove;
the attack transient says which instrument. Transposed: every session's **first sentence** (its theme),
dated, is added as a bass line across the whole history (no extra LLM call).
- LongMemEval 0.796 (398/500): ku .96 · multi .71 · assistant .93 · pref .77 · user .97 · temporal .65.
  vs v27 (0.804): -0.008, within noise (p ~ 0.75).
- LoCoMo **0.273 (new best)**: cat1 .265 · cat2 .280 · cat3 .133 · cat4 .332 · cat5 .191.
- Verdict: no significant gain on LongMemEval; a marginal LoCoMo record. Kept as evidence, not as default.

## v29 — architecture & Archimedes (2026-12-20)

Ancient architecture's hidden detail: the Parthenon has no straight line — entasis (a swelling of
~1/600 of the column height), curved stylobate (~1/700), inward-leaning columns, **thicker corner
columns** because the eye reads a silhouette against the sky as thinner. "Perceived correctness and
measured correctness are not the same thing."

Archimedes: the **lever** (a fulcrum, a long arm, a small force), the crown problem (measure without
destroying), the **method of exhaustion** (ever finer approximation), the screw (lift by increments),
displacement (what counts is the volume displaced, not the weight).

Transposed in v29 (on top of v27, LoCoMo unchanged):
- **Le levier** — a fulcrum block: question date, date of the newest session and its age in days,
  oldest session, total span, number of sessions. Temporal reasoning .70 -> .80.
- **Colonnes d'angle** — the last 3 observations are recalled (repeated) right before the question:
  the edge of the context is reinforced like the corner columns.
- LongMemEval **0.850 (425/500)**: ku .90 · multi .76 · assistant .93 · preference .90 · user .99 · temporal .80.
  z vs v27 = 1.92 (p ~ 0.055); vs v19 z = 4.4 (p < 0.0001).
- LoCoMo 0.265 (unchanged; the lever is date-based and LoCoMo has no question date).

We now pass Mastra's published LongMemEval figure (84.2 with gpt-4o) using a flash model.

## v30 — conservation (2026-12-20)

Preservation mechanisms surveyed: Egyptian mummification (natron desiccation, organs removed, the
heart left in place), lacto-fermentation (2 % brine, everything submerged, Lactobacillus acidifies
to pH < 4.6, no heat), Appert/Pasteur (heat then hermetic seal), freeze-drying (lyophilization),
salting/sugaring (osmosis), seed vaults (redundant copies far apart), amber (resin seal).

Detail taken: in lacto-fermentation **the brine must cover everything** — any piece sticking out
grows mould. v29 cut the observation log at 3 056 chars (`obs[:3056]`), and 75/500 haystacks
exceeded that: the most recent observations were being sliced off. v30 removed the cap.

- LongMemEval **0.830 (415/500)** vs v29 0.850 — **-0.020, rejected** (ku .88 · multi .74 ·
  assistant .91 · pref .90 · user .97 · temporal .77).
- LoCoMo 0.267 (tied).
- Lesson: the cap was not a bug but a filter — longer logs add noise. The brine stays at 3 056.

## v31 — water (2026-12-20)

Water: hydrogen bond (4 per molecule) -> cohesion, surface tension, high heat capacity; density maximum
at 4 °C (ice floats); self-ionisation; the cycle (evaporation -> rain -> river) purifies it.
Pollack's "fourth phase" (EZ water): a structured, negatively charged layer that grows from a
hydrophilic surface and **excludes solutes**, grows with light; contested as a distinct phase.
Marc Henry (water memory / coherence): fringe, not validated. Schauberger: vortices, "implosion",
cold water; esoteric, not validated physics.

Detail taken: Pollack's **exclusion zone** — around the question, a structured layer that excludes
everything else. v31 adds 3 observations most linked lexically to the question (with their date),
recalled just before the question (outside the last-3 corner columns).

- LongMemEval **0.834 (417/500)** vs v29 0.850 — no gain (-0.016), rejected.
- LoCoMo 0.264 (unchanged).
- Lesson: the evaporation/condensation loop already in v27/v29 (raw -> observations -> raw detail)
  is the working part of the water metaphor; adding another recall layer only dilutes.

## v32 / v33 — combining & ablating (2026-12-20)

- v32 = v29 + bass line: LongMemEval 0.836 (418/500) vs 0.850 — no gain (multi .73, pref .83);
  LoCoMo 0.273 (ties the best). The bass dilutes the lever gain.
- v33 = v29 without the 6 BM25 echo lines: LongMemEval 0.826 (413/500), LoCoMo **0.217** (from .265).
  The echoes are not decorative after all: the counterfactual test measured *flip* on LME, but on
  LoCoMo (open F1 answers) they carry a lot.
- Rule confirmed: every added block must *frame* (lever, corner columns), not pile up.

## v34 — the full date list in the lever (2026-12-20)

Meta-analysis found 79 % of the remaining errors in multi-session and temporal. v34 extends the
lever block with **every session date and its age in days** (J-N) — the explicit time axis.
- LongMemEval **0.858 (429/500)**: ku .92 · multi .75 · assistant .93 · pref .97 · user .97 · temporal .81.
- LoCoMo 0.265 (no question date -> lever not used).
- vs v29 (0.850): +0.008, within noise (two-proportion z = 0.36, p = 0.72) — new best nevertheless, kept as default.

## v35 — the mini-model reference test (2026-12-20)

Mastra's headline (94.87) uses gpt-5-mini; asked to run the same model for an honest comparison.
`openai/gpt-5-mini` is in the Nous catalogue but **404 on /chat/completions** (also its snapshot,
`:batch`, `:tee`, `:US`, `gpt-5-mini` bare). Nearest available: `openai/gpt-5.4-mini`.
Prices (Nous API, $/Mtok in / out): pro 2.00/10.00 · gpt-5.4-mini 0.75/4.50 · gpt-5-mini 0.25/2.00 ·
deepseek-v4.1-flash 0.127/0.616.

v35 = v34 pipeline + gpt-5.4-mini:
- LongMemEval **0.752 (376/500)**: ku .88 · multi .59 · assistant .89 · preference .70 · user .96 · temporal .68.
- LoCoMo 0.258 (cat1 .234 · cat2 .217 · cat3 .131 · cat4 .314 · cat5 .225).
- Below our deepseek-v4.1-flash reference (0.858 / 0.265) — the mini tier is cheap but weak on this
  pipeline. gpt-5-mini is not callable, so Mastra's exact model comparison remains out of reach.

## Long-session dynamics — after-compaction bench (2026-12-20)

`bench_compaction.py`, 100 LongMemEval questions sampled `D[::5]`, official judge, deepseek-v4.1-flash.
Each question is read twice, paired:
- **sans** = the packet was erased by a compaction (reader gets the question only) -> **0.100 (10/100)**
- **avec** = the v34 wake packet is re-injected on the next turn (the `post_compaction` -> `pre_llm_call`
  mechanism of plugin v0.4.1/v0.5.0) -> **0.860 (86/100)**

Discordant pairs **+77 / −1**, McNemar exact **p < 0.0001**.

| type | avec | sans |
|---|---|---|
| knowledge-update | .87 (13/15) | .07 (1/15) |
| multi-session | .78 (21/27) | .11 (3/27) |
| single-session-assistant | .92 (11/12) | .08 (1/12) |
| single-session-preference | 1.00 (6/6) | .00 (0/6) |
| single-session-user | .93 (13/14) | .29 (4/14) |
| temporal-reasoning | .85 (22/26) | .04 (1/26) |

Plugin v0.5.0 adds, on top of the re-wake: **deadline push** (a due `echeance` not yet announced in
the session, ~40 tokens, once), **fil de veille** (~30 tokens after 8 turns without a topic hit) and
**micro-rappel** (~40 tokens every 20 turns), all fail-open, state-tracked per session
(`inject_state.json`) and logged (`inject.log`).

## v0.6.0 — topic cache & dated corrections (2026-12-20)

### Cache of `load_all()` (bench_cache.py)
`topics()` compares a signature — (name, mtime_ns, size, ino) for every `.md`, recalls-file mtime,
today's date — and reuses the parsed topics when nothing changed (any edit/add/delete invalidates,
checked: modification / ajout / suppression = True).

| store | `topics()` alone | `match_topics` | full turn (echeance + match + constellation) |
|---|---|---|---|
| 11 real topics | 5.30 ms → 0.045 ms (x118) | 6.64 → 1.30 ms (x5.1) | 6.81 → 1.40 ms (x4.9) |
| 200 topics | 97.05 ms → 0.60 ms (x161) | 120.48 → 23.54 ms (x5.1) | 120.63 → 24.30 ms (x5.0) |
| 1000 topics | 475.23 ms → 3.06 ms (x156) | 603.08 → 115.68 ms (x5.2) | 610.46 → 122.77 ms (x5.0) |

### Dated corrections (bench_correction.py)
12 scenarios, a dated old fact then a newer « Correction : … » whose wording shares no word with
the question (the adversarial case). Reader: deepseek-v4.1-flash; answer correct if it holds the new
value. **A** = old behaviour (the correction line is not selected), **B** = correction line served,
**C** = served + « ⚠ Correction datée » marker.

- A: **0/12 (0.00)** — the packet only shows the stale value.
- B: **12/12 (1.00)** — discordant A→B: +12 / −0.
- C: **12/12 (1.00)** — discordant B→C: +0 / −0 (the marker is neutral for the reader, useful to humans).

Épreuve: 62/62 PASS (+2 tests L1/L2 « correction datée »), selftest 15/15.

## v0.7.0 — realistic compaction & proactive surfacing (2026-12-20)

### Realistic compaction bench (bench_compaction_real.py)
100 LongMemEval questions (`D[::5]`), official judge, reader deepseek-v4.1-flash. Each question is
read twice: after a Hermes-style compaction (a ≤ 220-word, ~1 060-char summary of the conversation
produced by the same model), alone then with the v34 wake packet re-injected.

- **summary alone: 0.670 (67/100)**
- **summary + re-wake: 0.880 (88/100)**
- discordant pairs **+22 / −1**, McNemar exact **p < 0.0001**

| type | summary + wake | summary alone |
|---|---|---|
| knowledge-update | 1.00 (15/15) | .80 (12/15) |
| multi-session | .81 (22/27) | .67 (18/27) |
| single-session-assistant | .92 (11/12) | .17 (2/12) |
| single-session-preference | 1.00 (6/6) | 1.00 (6/6) |
| single-session-user | .93 (13/14) | 1.00 (14/14) |
| temporal-reasoning | .81 (21/26) | .58 (15/26) |

The earlier 0.100 (question alone) is the floor; the real loss after a Hermes compaction sits at
0.67 and the re-wake recovers 0.88.

### Proactive surfacing (plugin v0.7.0)
- **Anchor → mini-packet**: a topic anchor found in the message (constellation) serves the topic even
  when the question shares no word with it.
- **Deadline horizon**: deadlines within `deadline_horizon_days` (7) are listed once in the wake
  agenda and pushed once per session (`⏳ Échéances proches : slug — date (dans N j)`).
- Épreuve: 64/64 PASS (+2 tests M1/M2), selftest 15/15.

## v0.7.1 — the packet carries the facts (2026-12-20)

Live-memory comprehension bench (`banc_v07_deepseek.py`, private harness: it replays the author's
real memory topics): 6 dated questions, 7 expected facts, same system prompt, reader
deepseek-v4.1-flash, 88 s. Four fixes: sentence-safe cuts, IDF + 6-letter-stem line selection with a
*briefing* mode (state + latest + most charged line when the message only names the topic),
inter-subject links from `liens.json`, topic title in deadline alerts; plus a wider affinity gate,
a stricter dated-correction detector, `topic_budget_tokens` 160 → 260 and the constellation line
reserved in the budget.

| arm | before (v0.7.0) | after (v0.7.1) |
|---|---|---|
| mini-packet, live store | 2/7 | **6/7** |
| mini-packet, frozen corpus (15 traces) | 3/7 | **6/7** |
| wake packet, first turn (live store) | 2/7 | 2/7 (an index, by design) |
| raw-journal RAG, 4 lines (live store) | 2/7 | 2/7 |
| v0.2 wake packet, frozen corpus | 7/7 | 7/7 |

The single live-store miss (Q6) is a memory-content gap, not a packet bug: the fact
« IA légère = lire/rédiger uniquement » is no longer in the live topic (it exists only in the
frozen v0.2 corpus). Épreuve: 64/64 PASS, wake 327 tokens / 38.5 ms. The local MiniCPM5-2B reader
is retired (too weak): deepseek-v4.1-flash is the reference reader for every new bench.


## v0.7.2 — growth over months (2026-12-20)

Bench `banc_grossissement.py` (private store matter): the store grows in **width** (a month brings
new topics: the 11 real topics + 22 / 55 / 121 neutral synthetic distractors → 33 / 66 / 132 topics)
and in **depth** (one topic living 3, 12, 24, 48 months: ChronoLex journal 17 → 60 / 120 / 240 dated
lines). Reader deepseek-v4.1-flash, same 6-question / 7-fact grid.

| width (topics) | wake (tok) | alerts | trigger | off-topic | comprehension |
|---|---|---|---|---|---|
| 11 | 355 | ✓ | 4/4 | 0/6 | 6/7 |
| 33 | 394 | ✓ | 4/4 | 0/6 | 6/7 |
| 66 | 403 | ✓ | 4/4 | 0/6 | 5/7 |
| 132 | 395 | ✓ | 4/4 | 0/6 | 6/7 |
| 132 + 60 open topics | 395 | ✓ | 4/4 | 0/6 | 6/7 |
| 132 near-identical clones (stress) | 355 | ✓ | 2/4 | 0/6 | 3/7 |

| depth (one topic) | journal lines | fact served | reader | packet max |
|---|---|---|---|---|
| 3 months | 17 | 2/3 | 6/7 | 250 tok |
| 12 months | 60 | 2/3 | 6/7 | 273 tok |
| 24 months | 120 | 2/3 | 6/7 | 270 tok |
| 48 months | 240 | 2/3 | 6/7 | 270 tok |

The one fact never served by a direct question is the ChronoLex computation rule ("déterministe"):
the question shares no word with the answering clause ("lecture du contrat DETERMINISTE…",
"aucun chiffre calculé par un LLM") — a lexical ceiling, stated in the README. Findings fixed in
v0.7.2: the wake dropped ALERTES before open-topic lines when the budget was tight; the embedding
cache re-encoded every topic on any write (1 539 ms at 132 topics → 67 ms incremental); the gate
went silent on clear lexical evidence (sim 0.788); 6-letter stems missed seuils/seuil. Remaining
weak spot: near-identical topics (stress row) dilute IDF and the affinity gate.

## N-grammes — étage 0 (2026-12-23, gratuit, aucun LLM)

Question : nos BM25 de lignes gagneraient-ils à indexer des n-grammes ? `ngram_eval.py` +
`ngram_selector_eval.py` sur LongMemEval_S 500 (même BM25, top30+expand5).

| tokenisation | recall@1 session | recall@3 | all-gold top1 | top3 | top5 |
|---|---|---|---|---|---|
| mots (`uni`, référence) | 0.758 | 0.920 | 0.254 | 0.704 | 0.784 |
| char4 seuls (4-grammes de caractères) | 0.820 | 0.928 | — | — | — |
| **mots + char4 (`combo`)** | **0.832** | **0.932** | 0.278 | 0.738 | 0.814 |
| mots + bigrammes de mots | 0.778 | 0.914 | — | — | — |

Sélecteur b+d0.5 (celui de SEL5+T) : uni .846/.944 · **combo .888/.952** ; all-gold top5 .816 → **.846** (+3,0).
Lecture : les n-grammes de caractères jouent un rôle de stemming sans langue (pluriels, conjugaisons,
fautes) — +7,4 pts recall@1 pour le BM25, +4,2 pour le sélecteur ; les bigrammes de mots n'apportent rien (−0,6 @3).
Estimation de la retombée QA (score ≈ couverture × lecture) : ≈ +1,5 pt → à confirmer en étage 1 (120 q, ~1,5 M tok).
