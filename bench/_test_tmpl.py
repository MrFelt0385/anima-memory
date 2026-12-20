
import json, sys
from mlx_lm import load
tok = load("/Users/you/Projects/mlx-models/MiniCPM5-2B-MLX")[1]
msgs=[{"role":"system","content":"S"},{"role":"user","content":"U"}]
try:
    p=tok.apply_chat_template(msgs, add_generation_prompt=True)
    print("TEMPLATE>", repr(p[-500:]))
except Exception as e: print("ERR", e)
try:
    p2=tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
    print("NOTHINK>", repr(p2[-500:]))
except Exception as e: print("ERR2", type(e).__name__, e)
import inspect
print(inspect.signature(tok.apply_chat_template))
