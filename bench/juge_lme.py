#!/usr/bin/env python3
"""Juge officiel LongMemEval (get_anscheck_prompt du dépôt xiaowu0162/LongMemEval),
appliqué aux réponses déjà générées dans lme_v3_resultats.json.
Juge = deepseek-v4.1-flash-1214 (API Nous, OAuth de la passerelle). Réutilise ask() de pilote_v2_deepseek."""
import json, sys, threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pilote_v2_deepseek as V

TEMPLATE_COMMON = ("I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. "
    "If the response only contains a subset of the information required by the answer, answer no. ")
T_TEMPORAL = TEMPLATE_COMMON + ("In addition, do not penalize off-by-one errors for the number of days. "
    "If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors "
    "(e.g., predicting 19 days when the answer is 18), the model's response is still correct. ")
T_UPDATE = ("I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. "
    "If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer. ")
T_PREF = ("I will give you a question, a rubric for desired personalized response, and a response from a model. "
    "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
    "The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly. ")

def prompt_for(task, q, gold, resp):
    if task == "temporal-reasoning":
        p = T_TEMPORAL
    elif task == "knowledge-update":
        p = T_UPDATE
    elif task == "single-session-preference":
        return (T_PREF + f"\nQuestion: {q}\n\nRubric: {gold}\n\nModel Response: {resp}\n\nIs the model response correct? Answer yes or no only.")
    else:
        p = TEMPLATE_COMMON
    return p + f"\nQuestion: {q}\n\nCorrect Answer: {gold}\n\nModel Response: {resp}\n\nIs the model response correct? Answer yes or no only."

def main():
    d = json.loads((HERE / "lme_v3_resultats.json").read_text())
    det = d["details"]
    def judge(t):
        for k in ("old", "new", "newb"):
            out = V.ask("", prompt_for(t["type"], t["q"], t["gold"], t[k]), "")  # ask met "Question:" si ctx vide -> on passe le prompt comme question
            t["j" + k] = int("yes" in out.lower() and "no" not in out.lower()[:3])
        return t
    # V.ask(ctx="", question=prompt, system="") -> user = "Question: {prompt}" ; acceptable mais on prefererait brut.
    # On refait un appel propre :
    def ask_raw(prompt):
        import urllib.request, json as J
        payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 5, "reasoning": {"enabled": False},
                   "messages": [{"role": "user", "content": prompt}]}
        req = urllib.request.Request(V.BASE + "/chat/completions", data=J.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
        for a in (1, 2):
            try:
                r = J.load(urllib.request.urlopen(req, timeout=90, context=V.CTX))
                return (r["choices"][0]["message"].get("content") or "").strip()
            except Exception as e:
                if a == 2:
                    return "ERR " + type(e).__name__
    def run(t):
        for k in ("old", "new", "newb"):
            out = ask_raw(prompt_for(t["type"], t["q"], t["gold"], t[k]))
            t["j" + k] = 1 if ("yes" in out.lower() and "no" not in out.lower()) else 0
            t["jl" + k] = out[:10]
        return t
    done = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(run, det), 1):
            done.append(r)
            if i % 20 == 0: print(f"… juge {i}/{len(det)}", flush=True)
    per = defaultdict(lambda: defaultdict(list))
    for t in done:
        for k in ("old", "new", "newb"):
            per[t["type"]][k].append(t["j" + k])
    print("\n=== LongMemEval oracle (60 q) — JUGE OFFICIEL (yes/no), deepseek-v4.1-flash-1214 ===")
    for c in sorted(per):
        m = {k: sum(per[c][k]) / len(per[c][k]) for k in ("old", "new", "newb")}
        print(f"  {c:28s} (n={len(per[c]['old'])}) : OLD {m['old']:.2f} · NEW {m['new']:.2f} · SANS-DATES {m['newb']:.2f}")
    g = {k: sum(t["j" + k] for t in done) / len(done) for k in ("old", "new", "newb")}
    print(f"  GLOBAL ACCURACY : OLD {g['old']:.3f} · NEW {g['new']:.3f} · SANS-DATES {g['newb']:.3f}")
    (HERE / "lme_v3_juge.json").write_text(json.dumps({"global": {k: round(v,3) for k,v in g.items()}, "details": done}, ensure_ascii=False))
    print("calls API :", V.N_CALLS[0] + 3*len(det))

main()
