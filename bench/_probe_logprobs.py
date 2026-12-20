
import json, sys, os
sys.path.insert(0, "/Users/you/Projects/memoire-anima/bench-publics")
import pilote_v2_deepseek as V
import urllib.request, json as J
payload = {"model": V.MODEL, "temperature": 0, "max_tokens": 12,
           "reasoning": {"enabled": False},
           "logprobs": True, "top_logprobs": 3,
           "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}]}
req = urllib.request.Request(V.BASE + "/chat/completions", data=J.dumps(payload).encode(),
    headers={"Content-Type": "application/json", "Authorization": "Bearer " + V.KEY})
try:
    r = J.load(urllib.request.urlopen(req, timeout=60, context=V.CTX))
    ch = r["choices"][0]
    print("logprobs?" , list(ch.keys()))
    print(J.dumps(ch.get("logprobs"), ensure_ascii=False)[:800])
    print("usage", r.get("usage"))
except Exception as e:
    print("ERR", type(e).__name__, str(e)[:500])
