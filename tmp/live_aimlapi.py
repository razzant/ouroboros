"""One live chat call through Ouroboros' own LLMClient on the aimlapi:: route (key read from env, never printed)."""
import os
import sys
import tempfile

sys.path.insert(0, os.getcwd())
os.environ.setdefault("OUROBOROS_DATA_DIR", tempfile.mkdtemp(prefix="ob-live-"))
os.environ["AIMLAPI_API_KEY"] = os.environ.get("AIMLAPI_API_KEY") or os.environ.get("AIML_API_KEY", "")
for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
    os.environ.pop(k, None)

from ouroboros.llm import LLMClient  # noqa: E402
from ouroboros.llm_routing import resolve_target  # noqa: E402

model = "aimlapi::google/gemini-3.8-flash"
target = resolve_target(model, {"AIMLAPI_API_KEY": os.environ["AIMLAPI_API_KEY"]})
print("provider:", target["provider"], "base_url:", target["base_url"], "model:", target["resolved_model"])
client = LLMClient()
tools = [{"type": "function", "function": {"name": "get_time", "description": "Current time in a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
out = client.chat([{"role": "user", "content": "Reply with exactly: pong"}], model, reasoning_effort="low",
                  max_tokens=64)
msg, usage = out[0], out[1]
print("reply:", repr((msg.get("content") or "")[:80]))
print("usage:", {k: usage.get(k) for k in ("provider", "resolved_model", "prompt_tokens", "completion_tokens", "cost")})
out = client.chat([{"role": "user", "content": "What time is it in Paris? Use the tool."}], model, tools=tools,
                  reasoning_effort="low", max_tokens=256)
calls = out[0].get("tool_calls") or []
print("tool_calls:", [(c.get("function") or {}).get("name") for c in calls])
