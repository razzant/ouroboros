import copy
import json
import os
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import pytest


sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestLocalToolCallParsing(unittest.TestCase):
    def test_parses_pure_tool_call_blocks(self):
        from ouroboros.llm import LLMClient

        msg = {
            "content": """
<tool_call>
{"name": "read_file", "arguments": {"path": "README.md"}}
</tool_call>
<tool_call>
{"name": "write_file", "arguments": {"path": "notes.txt", "content": "hello"}}
</tool_call>
""",
            "tool_calls": [],
        }

        parsed = LLMClient._parse_tool_calls_from_content(
            msg,
            {"read_file", "write_file"},
        )

        self.assertEqual(len(parsed["tool_calls"]), 2)
        self.assertIsNone(parsed["content"])
        self.assertEqual(parsed["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(
            json.loads(parsed["tool_calls"][0]["function"]["arguments"]),
            {"path": "README.md"},
        )

    def test_words_before_the_calls_stay_the_replys_content(self):
        """Text, then calls to the end of the reply, as llama.cpp reads Qwen (b12421 ``qwen3-coder.cpp``): its template
        renders an assistant's content before its calls, so the words stay where the model sees them next turn."""
        from ouroboros.llm import LLMClient

        msg = {
            "content": """
Sure, I will use the tool now.

<tool_call>
{"name": "read_file", "arguments": {"path": "README.md"}}
</tool_call>
""",
            "tool_calls": [],
        }

        parsed = LLMClient._parse_tool_calls_from_content(msg, {"read_file"})

        self.assertEqual([call["function"]["name"] for call in parsed["tool_calls"]], ["read_file"])
        self.assertEqual(parsed["content"], "Sure, I will use the tool now.")

    def test_rejects_unknown_tool_names(self):
        from ouroboros.llm import LLMClient

        msg = {
            "content": """
<tool_call>
{"name": "repo_delete_everything", "arguments": {}}
</tool_call>
""",
            "tool_calls": [],
        }

        parsed = LLMClient._parse_tool_calls_from_content(msg, {"read_file"})

        self.assertEqual(parsed, msg)

    def test_rejects_non_object_arguments(self):
        from ouroboros.llm import LLMClient

        msg = {
            "content": """
<tool_call>
{"name": "read_file", "arguments": "README.md"}
</tool_call>
""",
            "tool_calls": [],
        }

        parsed = LLMClient._parse_tool_calls_from_content(msg, {"read_file"})

        self.assertEqual(parsed, msg)

    def test_parses_double_brace_qwen_format(self):
        """Qwen 3B copies Jinja2 template and outputs {{...}} instead of {...}."""
        from ouroboros.llm import LLMClient

        msg = {
            "content": '<tool_call>\n{{"name": "write_file", "arguments": {"content": "hello world", "path": "test.txt"}}}\n</tool_call>',
            "tool_calls": [],
        }

        parsed = LLMClient._parse_tool_calls_from_content(msg, {"write_file"})

        self.assertEqual(len(parsed["tool_calls"]), 1)
        self.assertIsNone(parsed["content"])
        self.assertEqual(parsed["tool_calls"][0]["function"]["name"], "write_file")
        args = json.loads(parsed["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["content"], "hello world")
        self.assertEqual(args["path"], "test.txt")


class TestStripReasoningWrappers(unittest.TestCase):
    """Qwen's leading reasoning wrappers before its first call (``local_reply_grammar``)."""

    def test_strips_think_block(self):
        from ouroboros.local_reply_grammar import strip_reasoning_wrappers
        text = "<think>let me reason</think>\n<tool_call>{}</tool_call>"
        cleaned, reasoning = strip_reasoning_wrappers(text)
        self.assertNotIn("<think>", cleaned)
        self.assertEqual(reasoning, "let me reason")
        self.assertIn("<tool_call>", cleaned)

    def test_strips_reasoning_block(self):
        from ouroboros.local_reply_grammar import strip_reasoning_wrappers
        text = "<reasoning>deep thoughts</reasoning>\n<tool_call>{}</tool_call>"
        cleaned, reasoning = strip_reasoning_wrappers(text)
        self.assertNotIn("<reasoning>", cleaned)
        self.assertEqual(reasoning, "deep thoughts")

    def test_no_wrapper_returns_unchanged(self):
        from ouroboros.local_reply_grammar import strip_reasoning_wrappers
        text = "<tool_call>{}</tool_call>"
        cleaned, reasoning = strip_reasoning_wrappers(text)
        self.assertEqual(cleaned, text)
        self.assertEqual(reasoning, "")

    def test_multiple_think_blocks_concatenated(self):
        from ouroboros.local_reply_grammar import strip_reasoning_wrappers
        text = "<think>first</think><think>second</think><tool_call>{}</tool_call>"
        cleaned, reasoning = strip_reasoning_wrappers(text)
        self.assertIn("first", reasoning)
        self.assertIn("second", reasoning)
        self.assertNotIn("<think>", cleaned)

    def test_empty_think_block(self):
        from ouroboros.local_reply_grammar import strip_reasoning_wrappers
        text = "<think></think><tool_call>{}</tool_call>"
        cleaned, reasoning = strip_reasoning_wrappers(text)
        self.assertEqual(reasoning, "")
        self.assertIn("<tool_call>", cleaned)

    def test_case_insensitive(self):
        from ouroboros.local_reply_grammar import strip_reasoning_wrappers
        text = "<THINK>reasoning</THINK><tool_call>{}</tool_call>"
        cleaned, reasoning = strip_reasoning_wrappers(text)
        self.assertEqual(reasoning, "reasoning")
        self.assertNotIn("<THINK>", cleaned)


class TestParseToolCallsWithThink(unittest.TestCase):
    """Tests for _parse_tool_calls_from_content with Qwen3 think blocks."""

    def test_parses_think_plus_tool_call(self):
        """Qwen3 canonical output: <think>...</think><tool_call>...</tool_call>."""
        from ouroboros.llm import LLMClient

        msg = {
            "content": (
                "<think>I need to read the file first.</think>\n"
                '<tool_call>\n{"name": "read_file", "arguments": {"path": "README.md"}}\n</tool_call>'
            ),
            "tool_calls": [],
        }
        parsed = LLMClient._parse_tool_calls_from_content(msg, {"read_file"})

        self.assertEqual(len(parsed["tool_calls"]), 1)
        self.assertEqual(parsed["tool_calls"][0]["function"]["name"], "read_file")
        # the calls are the reply; the reasoning rides beside them in ``reasoning`` (shown as reasoning, never sent)
        self.assertIsNone(parsed["content"])
        self.assertEqual(parsed["reasoning"], "I need to read the file first.")

    def test_reasoning_preserved_beside_the_calls(self):
        """The think-text is kept in ``reasoning``; content holds no reasoning."""
        from ouroboros.llm import LLMClient

        reasoning_text = "Let me check the path."
        msg = {
            "content": (
                f"<think>{reasoning_text}</think>"
                '<tool_call>\n{"name": "read_file", "arguments": {"path": "f.py"}}\n</tool_call>'
            ),
            "tool_calls": [],
        }
        parsed = LLMClient._parse_tool_calls_from_content(msg, {"read_file"})

        self.assertIsNone(parsed.get("content"))
        self.assertEqual(parsed["reasoning"], reasoning_text)

    def test_empty_think_block_content_is_none(self):
        """Empty <think> block → content=None (falsy, same as before)."""
        from ouroboros.llm import LLMClient

        msg = {
            "content": (
                "<think></think>"
                '<tool_call>\n{"name": "read_file", "arguments": {"path": "f.py"}}\n</tool_call>'
            ),
            "tool_calls": [],
        }
        parsed = LLMClient._parse_tool_calls_from_content(msg, {"read_file"})

        self.assertEqual(len(parsed["tool_calls"]), 1)
        self.assertIsNone(parsed["content"])  # empty reasoning → None

    def test_prose_before_a_call_is_its_content_and_prose_after_keeps_the_text(self):
        """Prose before the calls is the reply's words beside them; prose after a call leaves the reply its text."""
        from ouroboros.llm import LLMClient

        call = '<tool_call>\n{"name": "read_file", "arguments": {"path": "f.py"}}\n</tool_call>'
        parsed = LLMClient._parse_tool_calls_from_content({"content": f"Sure, I'll do that now.\n{call}"}, {"read_file"})
        self.assertEqual(len(parsed["tool_calls"]), 1)
        self.assertEqual(parsed["content"], "Sure, I'll do that now.")
        msg = {"content": f"{call}\nDone, I read it.", "tool_calls": []}
        self.assertIs(LLMClient._parse_tool_calls_from_content(msg, {"read_file"}), msg)

    def test_unknown_tool_inside_think_wrapper_rejected(self):
        """Unknown tool name inside a think-wrapped response is still rejected."""
        from ouroboros.llm import LLMClient

        msg = {
            "content": (
                "<think>I should delete everything.</think>\n"
                '<tool_call>\n{"name": "nuke_all", "arguments": {}}\n</tool_call>'
            ),
            "tool_calls": [],
        }
        parsed = LLMClient._parse_tool_calls_from_content(msg, {"read_file"})

        self.assertEqual(parsed, msg)

    def test_malformed_json_inside_think_wrapper_rejected(self):
        """Malformed JSON inside a think-wrapped tool_call is rejected."""
        from ouroboros.llm import LLMClient

        msg = {
            "content": (
                "<think>plan</think>\n"
                "<tool_call>\nnot valid json\n</tool_call>"
            ),
            "tool_calls": [],
        }
        parsed = LLMClient._parse_tool_calls_from_content(msg, {"read_file"})

        self.assertEqual(parsed, msg)

    def test_plain_tool_call_no_think_content_is_none(self):
        """Without think wrapper, content=None (original behaviour unchanged)."""
        from ouroboros.llm import LLMClient

        msg = {
            "content": '<tool_call>\n{"name": "read_file", "arguments": {"path": "f.py"}}\n</tool_call>',
            "tool_calls": [],
        }
        parsed = LLMClient._parse_tool_calls_from_content(msg, {"read_file"})

        self.assertEqual(len(parsed["tool_calls"]), 1)
        self.assertIsNone(parsed["content"])

    def test_literal_think_inside_tool_argument_not_stripped(self):
        """<think> and <reasoning> text that appears inside a JSON argument value MUST
        NOT be stripped — they are valid argument content, not model reasoning tags.
        This is a regression guard against the regex running over tool-call payloads.
        """
        from ouroboros.llm import LLMClient
        import json as _json

        # The argument value itself contains literal <think>...</think> text.
        arg_value = "<think>literal tag in arg</think>"
        msg = {
            "content": (
                f'<tool_call>\n{{"name": "write_file", "arguments": {{"content": "{arg_value}", "path": "out.txt"}}}}\n</tool_call>'
            ),
            "tool_calls": [],
        }
        parsed = LLMClient._parse_tool_calls_from_content(msg, {"write_file"})

        self.assertEqual(len(parsed["tool_calls"]), 1, "Tool call should be parsed")
        args = _json.loads(parsed["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(
            args["content"],
            arg_value,
            "Literal <think> tag inside JSON argument must NOT be stripped",
        )

    def test_think_wrapper_then_literal_think_in_argument(self):
        """Reasoning wrapper before tool_call is stripped; literal <think> inside JSON arg is preserved."""
        from ouroboros.llm import LLMClient
        import json as _json

        arg_value = "<think>doc example</think>"
        msg = {
            "content": (
                "<think>model reasoning goes here</think>\n"
                f'<tool_call>\n{{"name": "write_file", "arguments": {{"content": "{arg_value}"}}}}\n</tool_call>'
            ),
            "tool_calls": [],
        }
        parsed = LLMClient._parse_tool_calls_from_content(msg, {"write_file"})

        self.assertEqual(len(parsed["tool_calls"]), 1)
        # Reasoning from the wrapper block is beside the call
        self.assertEqual(parsed["reasoning"], "model reasoning goes here")
        # Argument value is untouched
        args = _json.loads(parsed["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["content"], arg_value)


# The reply Qwen3.8-27B-UD-Q4_K_M gave on 12 November 2026 to the product's own tool-calling probe
# (local_model.test_tool_calling), served by ouroboros.local_model_server on llama-cpp-python 0.3.36: its template
# opens <think> in the prompt, so the reasoning only closes, and it writes the call in the XML form (#3255).
QWEN38_REPLY = ("The user is asking for the current time and specifically requesting that I use the get_time tool. "
                "Let me call it.\n</think>\n\n<tool_call>\n<function=get_time>\n</function>\n</tool_call>")
READ_SCHEMA = {"read_file": {"type": "object", "properties": {
    "path": {"type": "string"}, "limit": {"type": "integer"}, "follow": {"type": "boolean"},
    "options": {"type": "object"}}}}


class TestCurrentQwenToolCalls(unittest.TestCase):
    """Qwen3.5 and later: reasoning that only closes, and <function=…><parameter=…> calls."""

    def test_the_real_qwen38_reply_is_a_tool_call_and_its_reasoning_stays_reasoning(self):
        from ouroboros.llm import LLMClient

        parsed = LLMClient._parse_tool_calls_from_content({"content": QWEN38_REPLY, "tool_calls": []}, {"get_time"})
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in parsed["tool_calls"]],
                         [("get_time", {})])
        self.assertTrue(parsed["reasoning"].startswith("The user is asking for the current time"))
        self.assertNotIn("</think>", parsed["reasoning"])
        self.assertIsNone(parsed["content"])

    def test_xml_values_take_the_types_the_tool_declares(self):
        from ouroboros.llm import LLMClient

        reply = ("<tool_call>\n<function=read_file>\n<parameter=path>\n42\n</parameter>\n<parameter=limit>\n5\n</parameter>\n"
                 "<parameter=follow>\ntrue\n</parameter>\n<parameter=options>\n{\"encoding\": \"utf-8\"}\n</parameter>\n"
                 "</function>\n</tool_call>")
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"read_file"}, READ_SCHEMA)
        self.assertEqual(json.loads(parsed["tool_calls"][0]["function"]["arguments"]),
                         {"path": "42", "limit": 5, "follow": True, "options": {"encoding": "utf-8"}})
        # Undeclared: a bare number or word stays the text the model wrote; only JSON structure is structure.
        bare = LLMClient._parse_tool_calls_from_content({"content": reply}, {"read_file"})
        self.assertEqual(json.loads(bare["tool_calls"][0]["function"]["arguments"]),
                         {"path": "42", "limit": "5", "follow": "true", "options": {"encoding": "utf-8"}})

    def test_an_xml_value_may_span_lines_as_a_written_file_does(self):
        from ouroboros.llm import LLMClient

        reply = ("<tool_call>\n<function=write_file>\n<parameter=path>\nnotes.md\n</parameter>\n<parameter=content>\n"
                 "# Notes\n\nFirst line.\nSecond line.\n\n</parameter>\n</function>\n</tool_call>")
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"write_file"})
        # The template writes "\nVALUE\n" around a value: exactly one newline goes on each side, the rest is the file.
        self.assertEqual(json.loads(parsed["tool_calls"][0]["function"]["arguments"]),
                         {"path": "notes.md", "content": "# Notes\n\nFirst line.\nSecond line.\n"})

    def test_reasoning_that_only_closes_does_not_hide_a_json_call(self):
        from ouroboros.llm import LLMClient

        reply = "I should look first.\n</think>\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n</tool_call>"
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"read_file"})
        self.assertEqual(parsed["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(parsed["reasoning"], "I should look first.")

    def test_prose_between_or_after_calls_keeps_the_reply_text(self):
        from ouroboros.llm import LLMClient

        call = "<tool_call>\n<function=get_time>\n</function>\n</tool_call>"
        for reply in (f"{call}\nAnd then:\n{call}", f"{call} done", f"Use {call} like this, then answer."):
            msg = {"content": reply, "tool_calls": []}
            self.assertIs(LLMClient._parse_tool_calls_from_content(msg, {"get_time"}), msg, reply)
        self.assertEqual(len(LLMClient._parse_tool_calls_from_content(
            {"content": f"{call}\n{call}"}, {"get_time"})["tool_calls"]), 2)
        before = LLMClient._parse_tool_calls_from_content({"content": f"Sure, here it is.\n{call}"}, {"get_time"})
        self.assertEqual((before["content"], len(before["tool_calls"])), ("Sure, here it is.", 1))

    def test_an_unknown_tool_or_stray_text_inside_the_function_is_refused(self):
        from ouroboros.llm import LLMClient

        for reply in ("<tool_call>\n<function=rm_rf>\n</function>\n</tool_call>",
                      "<tool_call>\n<function=get_time>\nnow please\n</function>\n</tool_call>",
                      "<tool_call>\n<function=get_time>\n</tool_call>"):
            msg = {"content": reply, "tool_calls": []}
            self.assertIs(LLMClient._parse_tool_calls_from_content(msg, {"get_time"}), msg, reply)


    def test_a_json_argument_may_hold_the_closing_tag_itself(self):
        from ouroboros.llm import LLMClient

        body = {"name": "write_file", "arguments": {"path": "t.py", "content": "x = '</tool_call>'\n"}}
        reply = "<tool_call>\n" + json.dumps(body) + "\n</tool_call>"
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"write_file"})
        self.assertEqual(json.loads(parsed["tool_calls"][0]["function"]["arguments"]), body["arguments"])
        msg = {"content": reply + " and done", "tool_calls": []}
        self.assertIs(LLMClient._parse_tool_calls_from_content(msg, {"write_file"}), msg)

    def test_a_parameter_that_may_be_a_string_keeps_the_text_written(self):
        from ouroboros.llm import LLMClient

        reply = '<tool_call>\n<function=note>\n<parameter=body>\n{"a": 1}\n</parameter>\n</function>\n</tool_call>'
        schemas = {"note": {"type": "object", "properties": {"body": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"note"}, schemas)
        self.assertEqual(json.loads(parsed["tool_calls"][0]["function"]["arguments"]), {"body": '{"a": 1}'})
        typed = {"note": {"type": "object", "properties": {"body": {"anyOf": [{"type": "object"}, {"type": "null"}]}}}}
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"note"}, typed)
        self.assertEqual(json.loads(parsed["tool_calls"][0]["function"]["arguments"]), {"body": {"a": 1}})


class TestSplitLeadingReasoning(unittest.TestCase):

    def test_leading_reasoning_in_either_shape_is_split_off_and_other_text_is_left_whole(self):
        from ouroboros.llm_local import _split_leading_reasoning as split

        self.assertEqual(split("<think>plan</think>\n\nHello."), ("Hello.", "plan"))
        self.assertEqual(split("plan\n</think>\n\nHello."), ("Hello.", "plan"))
        self.assertEqual(split("Hello."), ("Hello.", ""))
        mention = "Tags look like <think>x</think> in Qwen."
        self.assertEqual(split(mention), (mention, ""))


def test_the_local_lane_answers_without_its_reasoning_and_calls_tools_the_new_way(tmp_path, monkeypatch):
    """Through the lane itself: a plain answer arrives without the model's reasoning (kept as reasoning_content),
    and a current-Qwen XML call with typed parameters becomes a structured tool call."""
    import copy
    from types import SimpleNamespace

    from ouroboros import llm_local, local_model, usage_accounting as ua
    from ouroboros.llm import LLMClient

    replies = ["I am greeting my human.\n</think>\n\nHello. I am Ouroboros.",
               "Read it.\n</think>\n<tool_call>\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n"
               "<parameter=limit>\n3\n</parameter>\n</function>\n</tool_call>",
               # An empty reasoning block, written whole (Qwen3 told not to think) or only closed (Qwen3.5 and later).
               "<think>\n\n</think>\n\nHi.", "\n</think>\n\nHi again.", "\n</think>\n",
               # Reasoning the server already separated is the server's: the answer is left as it came.
               {"content": "Qwen closes it so:\n</think>\nThen it answers.", "reasoning_content": "plan"}]

    class Response:
        def __init__(self, content):
            fields = content if isinstance(content, dict) else {"content": content}
            self.body = {"choices": [{"message": {"role": "assistant", **fields}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

        def model_dump(self):
            return copy.deepcopy(self.body)

    client = LLMClient(api_key="unused")
    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(serving_context_evidence=lambda: {}))
    monkeypatch.setattr(llm_local, "local_context_limits", lambda maximum, evidence=None: (0, maximum))
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **payload: Response(replies.pop(0))))))
    tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file.",
                                                "parameters": READ_SCHEMA["read_file"]}}]
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="local-qwen")):
        answer, _ = client.chat(messages=[{"role": "user", "content": "hi"}], model="local", use_local=True, max_tokens=64)
        call, _ = client.chat(messages=[{"role": "user", "content": "read"}], model="local", use_local=True,
                              max_tokens=64, tools=tools)
        quiet = [client.chat(messages=[{"role": "user", "content": "hi"}], model="local", use_local=True,
                             max_tokens=64)[0] for _ in range(4)]
    assert answer["content"] == "Hello. I am Ouroboros." and answer["reasoning_content"] == "I am greeting my human."
    # No bare tag reaches the owner; a reply that was only a closed empty block is empty, so the loop's recovery sees it.
    assert [m["content"] for m in quiet] == ["Hi.", "Hi again.", "", "Qwen closes it so:\n</think>\nThen it answers."]
    assert [m.get("reasoning_content") for m in quiet] == [None, None, None, "plan"]
    assert json.loads(call["tool_calls"][0]["function"]["arguments"]) == {"path": "README.md", "limit": 3}
    assert call["content"] is None and call["reasoning"] == "Read it."


def test_the_wizard_presets_and_the_factory_window_start_a_fresh_install():
    """The presets name the current Qwen generation and open the factory window, which a fresh install's first turn
    fits in (about 34K tokens of input beside the reply, measured on Qwen3.8-27B on 12 November 2026); a window of
    16,384 refused that turn on every preset."""
    from ouroboros.local_model import RUNTIME_PROBE, local_model_settings
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS
    from ouroboros.settings_setup_contract import _LOCAL_PRESETS

    window = SETTINGS_DEFAULTS["LOCAL_MODEL_CONTEXT_LENGTH"]
    assert window == 80000  # the memory guard's 20,000 beside work and the reply (owner, 29.11.2026)
    assert {preset["contextLength"] for preset in _LOCAL_PRESETS.values()} == {window}
    assert all(preset["source"].startswith("unsloth/Qwen3.") and preset["filename"].endswith(".gguf")
               for preset in _LOCAL_PRESETS.values())
    assert local_model_settings({})["LOCAL_MODEL_CONTEXT_LENGTH"] == window
    assert local_model_settings({"LOCAL_MODEL_CONTEXT_LENGTH": 0})["LOCAL_MODEL_CONTEXT_LENGTH"] == window
    assert local_model_settings({"LOCAL_MODEL_CONTEXT_LENGTH": 8192})["LOCAL_MODEL_CONTEXT_LENGTH"] == 8192
    # The runtime counts as installed only when the server it is started as can import.
    assert "llama_cpp.server.app" in RUNTIME_PROBE



class TestReplayedCallsAndReasoningShapes(unittest.TestCase):
    """The second round of a tool task, and the reasoning shapes both paths must read alike."""

    def test_a_replayed_call_renders_with_object_arguments_first_and_as_text_only_if_objects_fail(self):
        """A template is handed a replayed call's arguments as the object they encode, whether it would fail on the
        JSON text (Qwen3.5's ``arguments|items``) or print it in a notation its model never wrote (Gemma 4's unsloth
        template, 27 of 113 templates the TC council rendered); llama.cpp's own server does the same
        (``common/chat.cpp`` ``func_args_not_string``). Only a template that fails on the object gets the text."""
        from ouroboros.local_model_server import object_tool_arguments, served_formatter_call

        history = [{"role": "user", "content": "read it"},
                   {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": {
                       "name": "read_file", "arguments": '{"path": "README.md", "limit": 3}'}}]},
                   {"role": "tool", "tool_call_id": "c0", "content": "one"}]
        seen = []

        def iterating(_self, *, messages, **kwargs):  # a Qwen3.5+ template: tool_call.arguments|items
            arguments = messages[1]["tool_calls"][0]["function"]["arguments"]
            if not isinstance(arguments, dict):
                raise TypeError("Can only get item pairs from a mapping.")
            seen.append(arguments)
            return "rendered"

        def printing(_self, *, messages, **kwargs):  # a template that writes either as it is given
            seen.append(messages[1]["tool_calls"][0]["function"]["arguments"])
            return "rendered"

        def texting(_self, *, messages, **kwargs):  # a template that takes the text alone (functionary v3.2)
            arguments = messages[1]["tool_calls"][0]["function"]["arguments"]
            if not isinstance(arguments, str):
                raise TypeError("can only concatenate str")
            seen.append(arguments)
            return "rendered"

        self.assertEqual(served_formatter_call(iterating)(None, messages=history), "rendered")
        self.assertEqual(seen.pop(), {"path": "README.md", "limit": 3})
        self.assertEqual(served_formatter_call(printing)(None, messages=history), "rendered")
        self.assertEqual(seen, [{"path": "README.md", "limit": 3}])  # the object, and no second render
        seen.clear()
        self.assertEqual(served_formatter_call(texting)(None, messages=history), "rendered")
        self.assertEqual(seen.pop(), '{"path": "README.md", "limit": 3}')
        self.assertEqual(history[1]["tool_calls"][0]["function"]["arguments"], '{"path": "README.md", "limit": 3}')
        odd = [history[0], {"role": "assistant", "tool_calls": [{"function": {"name": "x", "arguments": "not json"}}]}]
        self.assertEqual(object_tool_arguments(odd), odd)
        deep = '{"path": ' + "[" * 1_000_000  # past Python 3.14's C-stack bound (about 115k), not only 1000 frames
        with self.assertRaises(RecursionError):  # the witness: the decoder refuses the depth
            json.loads(deep)
        too_deep = [history[0], {"role": "assistant", "tool_calls": [{"function": {"name": "x", "arguments": deep}},
                                                                     history[1]["tool_calls"][0]]}]
        replayed = object_tool_arguments(too_deep)  # nothing raises: the raw text stays, its neighbour converts
        self.assertIs(replayed[1]["tool_calls"][0]["function"]["arguments"], deep)
        self.assertEqual(replayed[1]["tool_calls"][1]["function"]["arguments"], {"path": "README.md", "limit": 3})
        with self.assertRaises(TypeError):  # converted still fails on the raw text: the template's own error
            served_formatter_call(iterating)(None, messages=too_deep)
        alone = [history[0], {"role": "assistant", "tool_calls": [{"function": {"name": "x", "arguments": deep}}]}]
        self.assertEqual(object_tool_arguments(alone), alone)
        with self.assertRaises(TypeError):  # nothing changed: the first formatter error stands, unmasked
            served_formatter_call(iterating)(None, messages=alone)
        with self.assertRaises(TypeError):  # a template error the conversion cannot change stays the error
            served_formatter_call(iterating)(None, messages=odd)

    def test_the_server_process_installs_the_retry_once(self):
        import sys
        import types
        from ouroboros.local_model_server import install_served_formatter_call

        class Formatter:
            def __call__(self, *, messages, **kwargs):
                return messages

        package, module = types.ModuleType("llama_cpp"), types.ModuleType("llama_cpp.llama_chat_format")
        module.Jinja2ChatFormatter, package.llama_chat_format = Formatter, module
        module.chat_formatter_to_chat_completion_handler = lambda chat_formatter: chat_formatter
        saved = {name: sys.modules.get(name) for name in ("llama_cpp", "llama_cpp.llama_chat_format")}
        sys.modules.update({"llama_cpp": package, "llama_cpp.llama_chat_format": module})
        try:
            install_served_formatter_call()
            first = Formatter.__call__
            install_served_formatter_call()
            self.assertIs(Formatter.__call__, first)
            self.assertTrue(first._ouroboros_served_call)
        finally:
            for name, value in saved.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value

    def test_the_owned_server_installs_the_retry_before_it_serves(self):
        import sys
        import types
        from ouroboros import local_model_server

        class Formatter:
            def __call__(self, *, messages, **kwargs):
                return messages

        served = []
        package, chat_format = types.ModuleType("llama_cpp"), types.ModuleType("llama_cpp.llama_chat_format")
        server_package, server_main = types.ModuleType("llama_cpp.server"), types.ModuleType("llama_cpp.server.__main__")
        chat_format.Jinja2ChatFormatter, package.llama_chat_format = Formatter, chat_format
        chat_format.chat_formatter_to_chat_completion_handler = lambda chat_formatter: chat_formatter
        server_main.create_app = lambda *a, **k: None
        server_main.main = lambda: served.append(getattr(Formatter.__call__, "_ouroboros_served_call", False))
        package.server, server_package.__main__ = server_package, server_main
        names = ("llama_cpp", "llama_cpp.llama_chat_format", "llama_cpp.server", "llama_cpp.server.__main__")
        saved = {name: sys.modules.get(name) for name in names}
        sys.modules.update(dict(zip(names, (package, chat_format, server_package, server_main))))
        try:
            local_model_server.main()
            self.assertEqual(served, [True], "the vendor server starts with the retry already in place")
        finally:
            for name, value in saved.items():
                if value is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value

    def test_reasoning_that_mentions_a_call_still_ends_at_its_own_closing_line(self):
        from ouroboros.llm import LLMClient
        from ouroboros.llm_local import _split_leading_reasoning as split

        reply = ("I will answer with a <tool_call> block naming get_time.\n</think>\n\n"
                 "<tool_call>\n<function=get_time>\n</function>\n</tool_call>")
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"get_time"})
        self.assertEqual(parsed["tool_calls"][0]["function"]["name"], "get_time")
        self.assertTrue(parsed["reasoning"].startswith("I will answer with a <tool_call> block"))
        mention = "Qwen ends its reasoning with </think> and then answers."
        self.assertEqual(split(mention), (mention, ""))
        self.assertEqual(split("checking\n</think>\nIt is noon."), ("It is noon.", "checking"))

    def test_odd_schemas_never_raise_and_a_declared_boolean_reads_python_style(self):
        from ouroboros.llm import LLMClient

        reply = "<tool_call>\n<function=f>\n<parameter=flag>\nFalse\n</parameter>\n</function>\n</tool_call>"
        for schemas in ({"f": {"type": "object", "properties": ["flag"]}}, {"f": {"properties": {"flag": {"type": 5}}}},
                        {"f": {"properties": {"flag": {"anyOf": {"type": "string"}}}}}, ["not a mapping"]):
            parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"f"}, schemas)
            self.assertEqual(json.loads(parsed["tool_calls"][0]["function"]["arguments"]), {"flag": "False"}, schemas)
        typed = {"f": {"type": "object", "properties": {"flag": {"type": "boolean"}}}}
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"f"}, typed)
        self.assertEqual(json.loads(parsed["tool_calls"][0]["function"]["arguments"]), {"flag": False})


def test_reasoning_beside_parsed_calls_reaches_progress_as_reasoning_only():
    """Through the progress consumer (panel 7, Astra): reasoning extracted from a local XML or JSON call is shown as the
    model's reasoning, never as its words, and the parsed call is kept."""
    from ouroboros.llm import LLMClient
    from ouroboros.loop_messages import _emit_round_progress

    json_reply = ("I should look first.\n</think>\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": "
                  "{\"path\": \"a\"}}\n</tool_call>")
    for reply, tool in ((QWEN38_REPLY, "get_time"), (json_reply, "read_file")):
        parsed = LLMClient._parse_tool_calls_from_content(
            {"role": "assistant", "content": reply, "tool_calls": []}, {tool})
        assert [call["function"]["name"] for call in parsed["tool_calls"]] == [tool]
        shown, trace = [], {"reasoning_notes": []}
        _emit_round_progress(parsed["content"], parsed, lambda text, **meta: shown.append((text, meta)), trace)
        assert shown == [(reply.split("\n</think>")[0], {"narration": True, "reasoning": True})]
        assert trace["reasoning_notes"] == []  # reasoning is not the model's narration of its work



# ---------------------------------------------------------------------------------------------------------------------
# Gemma 4 on the built-in model (council TC r1, 2026-12-02): its calls and thought channels, read from the reply's text
# ---------------------------------------------------------------------------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures" / "local_reasoning"
GEMMA4_TEMPLATE = FIXTURES / "unsloth-gemma-4-12b-it-chat-template.jinja"
QWEN35_TEMPLATE = FIXTURES / "llama-b12421-qwen35-9b-chat-template.jinja"
Q = '<|"|>'  # Gemma 4's string delimiter


def _tool(name, properties=None):
    return {"type": "function", "function": {"name": name, "description": f"The {name} tool.",
                                             "parameters": {"type": "object", "properties": properties or {}}}}


def _calls(message):
    return [(call["function"]["name"], json.loads(call["function"]["arguments"]))
            for call in message.get("tool_calls") or []]


def _vendor_render(path):
    """A GGUF chat template rendered as llama-cpp-python 0.3.38's ``Jinja2ChatFormatter`` renders it: its environment,
    its ``tojson`` and the globals it passes (``llama_chat_format.py``)."""
    jinja2 = pytest.importorskip("jinja2")  # a dev dependency; the app's own commit gate may lack it
    from jinja2.ext import loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    environment = ImmutableSandboxedEnvironment(loader=jinja2.BaseLoader(), trim_blocks=True, lstrip_blocks=True,
                                                extensions=[loopcontrols])
    environment.filters["tojson"] = lambda value, ensure_ascii=False, indent=None, separators=None, sort_keys=False: (
        json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys))
    template = environment.from_string(path.read_text(encoding="utf-8"))

    def raise_exception(message):
        raise ValueError(message)

    def render(_self=None, *, messages, tools=None, add_generation_prompt=True, **kwargs):
        return template.render(messages=messages, eos_token="<eos>", bos_token="<bos>", raise_exception=raise_exception,
                               add_generation_prompt=add_generation_prompt, functions=None, function_call=None,
                               tools=tools, tool_choice=None, strftime_now=lambda _form: "2026-12-02", **kwargs)

    return render


_PIECES = ["a", "b c", "x,y", "}{", "][", ":", "'", '"', "\\", "\n", "\t", "<|", "|>", '<|"', '"|>', "call:",
           "<tool_call|>", "<|tool_call>", "<channel|>", "<|channel>", "</tool_call>", "é", "привет", "🌍", "0", "-1",
           "true", "null", "{k:1}", ""]


def _gemma4_value(rng, depth=0):
    kind = rng.choice("sifbnld" if depth < 3 else "sib")
    if kind == "s":
        text = "".join(rng.choice(_PIECES) for _ in range(rng.randint(0, 5)))
        while Q in text:  # the delimiter itself has no spelling inside a string: the template escapes nothing
            text = text.replace(Q, "<|''|>")
        return text
    if kind == "i":
        return rng.randint(-10 ** 12, 10 ** 12)
    if kind == "f":
        return rng.choice([0.5, -2.25, 3e-07, 1.5e20, 1e-05, 12.0])
    if kind == "b":
        return rng.choice([True, False])
    if kind == "n":
        return None
    if kind == "l":
        return [_gemma4_value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {rng.choice(["k", "key_2", "content-type", "x"]) + str(j): _gemma4_value(rng, depth + 1)
            for j in range(rng.randint(0, 3))}


def _gemma4_turn(render, calls, thought=None):
    """The model's own bytes for an assistant turn with ``calls`` (object arguments), as its template renders the
    turn, up to where generation stops: ``<|tool_response>``, an end-of-generation token of Gemma 4's vocabulary."""
    message = {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": arguments}}
        for i, (name, arguments) in enumerate(calls)]}
    if thought is not None:
        message["reasoning_content"] = thought
    text = render(messages=[{"role": "user", "content": "go"}, message], add_generation_prompt=False)
    start = text.rindex("<|turn>model\n") + len("<|turn>model\n")
    return text[start:text.index("<|tool_response>", start)]


def test_gemma4_calls_its_template_renders_are_read_back_whole():
    """Round trip, fixed seed: the real Gemma 4 template renders an assistant turn with calls, alone or after its
    thought, and the built-in lane reads back the same calls and thought. Strings may hold quotes, newlines, braces,
    either grammar's markers and delimiter-like text; only the delimiter itself has no spelling."""
    from ouroboros.llm import LLMClient

    render = _vendor_render(GEMMA4_TEMPLATE)
    names = ["read_file", "run_shell", "x_y"]
    hand = [{}, {"path": "/tmp/a b,c}.txt"}, {"q": 'he said "hi", {x: y}'}, {"text": "line1\nline2\ttab \\ back"},
            {"u": "привет 🌍 日本"}, {"s": ""}, {"n": 0, "f": -1.5, "e": 1e-05, "big": 12345678901234567890},
            {"b": True, "c": False, "z": None}, {"list": [1, "two", [3, {"four": 4}], None, True]},
            {"nested": {"inner": {"deep": [{"k": "v"}]}}}, {"marks": "<|channel>thought\nnot mine<channel|>"},
            {"code": "def f(x):\n    return {'a': x}  # <tool_call|> <|tool_call>call:x{}"},
            {"colon": "a:b:c", "brace": "}{", "bracket": "]["}]
    cases = [([("read_file", arguments)], None) for arguments in hand]
    rng = random.Random(20261202)
    for _ in range(400):
        calls = [(rng.choice(names), {f"p{j}": _gemma4_value(rng) for j in range(rng.randint(0, 4))})
                 for _ in range(rng.randint(1, 3))]
        cases.append((calls, rng.choice([None, "I read it first, then compare.", "plan:\n- one\n- two"])))
    for calls, thought in cases:
        reply = _gemma4_turn(render, calls, thought)
        parsed = LLMClient._parse_tool_calls_from_content({"role": "assistant", "content": reply}, set(names))
        assert _calls(parsed) == calls, reply
        assert (parsed["content"], parsed.get("reasoning", "")) == (None, thought or ""), reply


_QWEN_PIECES = ["a", "b c", "{x}", '"q"', "\n", "<", ">", "é", "привет", "true", "42", "[1]", "None", ""]
_QWEN_VALUES = {
    "string": lambda rng: "".join(rng.choice(_QWEN_PIECES) for _ in range(rng.randint(0, 5))),
    "integer": lambda rng: rng.randint(-10 ** 6, 10 ** 6),
    "number": lambda rng: rng.choice([0.5, -2.25, 1e-05, 1.5e20]),
    "boolean": lambda rng: rng.choice([True, False]),
    "object": lambda rng: {"k": rng.choice([1, "v", None, [1, "x"]]), "<b>": "&'"},
    "array": lambda rng: [rng.randint(0, 9), "s<p>", None],
}


def test_the_moved_qwen_reader_reads_back_its_templates_calls_and_words():
    """The same round trip for Qwen 3.5's real template (the stand's, llama.cpp b12421), typed by the declared schema
    as before the reader moved; words before the calls now stay the reply's content, where its template puts them."""
    from ouroboros.llm import LLMClient

    render = _vendor_render(QWEN35_TEMPLATE)
    kinds = sorted(_QWEN_VALUES)
    schemas = {name: {"type": "object", "properties": {f"{kind}_{name}": {"type": kind} for kind in kinds}}
               for name in ("read_file", "run_shell")}
    rng = random.Random(20261202)
    for _ in range(200):
        calls = [(name, {key: _QWEN_VALUES[key.split("_")[0]](rng)
                         for key in rng.sample(sorted(schemas[name]["properties"]), rng.randint(0, 3))})
                 for name in (rng.choice(sorted(schemas)) for _ in range(rng.randint(1, 3)))]
        words, thought = rng.choice(["", "Let me check.", "Two things:\n- a\n- b"]), rng.choice(["", "Look first."])
        message = {"role": "assistant", "content": words, "reasoning_content": thought, "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": name, "arguments": arguments}}
            for i, (name, arguments) in enumerate(calls)]}
        text = render(messages=[{"role": "user", "content": "go"}, message], add_generation_prompt=False)
        opened = "<|im_start|>assistant\n<think>\n"  # the generation prompt: the template opens the reasoning
        start = text.rindex(opened) + len(opened)
        reply = text[start:text.index("<|im_end|>", start)]
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, set(schemas), schemas)
        assert _calls(parsed) == calls, reply
        assert (parsed["content"], parsed.get("reasoning", "")) == (words or None, thought), reply


# llama.cpp b12421 ``tests/test-chat.cpp`` (MIT), the Gemma 4 parser's own expectations, by the line each test starts
# on: reply, declared tools, then the words, reasoning and calls expected. Its reasoning_format=none case (3149) and the
# continuation cases (3385 on) are not this lane's: it always separates reasoning and never continues a final message.
LLAMA_CPP_GEMMA4 = [
    (3132, "Hello, world!", [], ("Hello, world!", "", [])),
    (3135, "<|channel>thought\nI'm\nthinking<channel|>Hello, world!\nWhat's up?", [],
     ("Hello, world!\nWhat's up?", "I'm\nthinking", [])),
    (3142, "<|channel>thought<channel|>Hello, world!\nWhat's up?", [], ("Hello, world!\nWhat's up?", "", [])),
    (3156, f"<|tool_call>call:get_time{{city:{Q}London{Q}}}<tool_call|>", ["get_time"],
     ("", "", [("get_time", {"city": "London"})])),
    (3164, f"<|tool_call>call:get_time{{city:{Q}San Francisco{Q}}}<tool_call|>", ["get_time"],
     ("", "", [("get_time", {"city": "San Francisco"})])),
    (3171, "<|tool_call>call:empty_args{}<tool_call|>", ["empty_args"], ("", "", [("empty_args", {})])),
    (3178, f"Hello, world!\nWhat's up?<|tool_call>call:get_time{{city:{Q}Paris{Q}}}<tool_call|>", ["get_time"],
     ("Hello, world!\nWhat's up?", "", [("get_time", {"city": "Paris"})])),
    (3185, f"<|tool_call>call:get_time{{city:{Q}Paris{Q}}}<tool_call|>", ["get_time"],
     ("", "", [("get_time", {"city": "Paris"})])),
    (3193, f"<|channel>thought\nI'm\nthinking<channel|><|tool_call>call:get_time{{city:{Q}Paris{Q}}}<tool_call|>",
     ["get_time"], ("", "I'm\nthinking", [("get_time", {"city": "Paris"})])),
    (3205, f"<|channel>thought\nI'm\nthinking<|tool_call>call:get_time{{city:{Q}Paris{Q}}}<tool_call|>", ["get_time"],
     ("", "I'm\nthinking", [("get_time", {"city": "Paris"})])),
    (3216, f"<|tool_call>call:get_time{{city:{Q}London{Q}}}<tool_call|>"
           f"<|tool_call>call:get_weather{{city:{Q}Paris{Q}}}<tool_call|>", ["get_time", "get_weather"],
     ("", "", [("get_time", {"city": "London"}), ("get_weather", {"city": "Paris"})])),
    (3228, "<|tool_call>call:special_function{arg1:42}<tool_call|>", ["special_function"],
     ("", "", [("special_function", {"arg1": 42})])),
    (3235, "<|tool_call>call:special_function{arg1:-7}<tool_call|>", ["special_function"],
     ("", "", [("special_function", {"arg1": -7})])),
    (3242, "<|tool_call>call:amount{orig:3.14}<tool_call|>", ["amount"], ("", "", [("amount", {"orig": 3.14})])),
    (3249, "<|tool_call>call:toggle{enabled:true}<tool_call|>", ["toggle"], ("", "", [("toggle", {"enabled": True})])),
    (3256, "<|tool_call>call:toggle{enabled:false}<tool_call|>", ["toggle"],
     ("", "", [("toggle", {"enabled": False})])),
    (3263, "<|tool_call>call:set_nullable{value:null}<tool_call|>", ["set_nullable"],
     ("", "", [("set_nullable", {"value": None})])),
    (3270, f"<|tool_call>call:todo_list{{todos:[{Q}buy milk{Q},{Q}walk dog{Q}]}}<tool_call|>", ["todo_list"],
     ("", "", [("todo_list", {"todos": ["buy milk", "walk dog"]})])),
    (3277, f"<|tool_call>call:set_config{{config:{{theme:{Q}dark{Q},count:3}}}}<tool_call|>", ["set_config"],
     ("", "", [("set_config", {"config": {"theme": "dark", "count": 3}})])),
    (3284, "<|tool_call>call:todo_list{todos:[]}<tool_call|>", ["todo_list"], ("", "", [("todo_list", {"todos": []})])),
    (3291, "<|tool_call>call:set_config{config:{}}<tool_call|>", ["set_config"],
     ("", "", [("set_config", {"config": {}})])),
    (3298, "<|tool_call>call:amount{orig:1.5e10}<tool_call|>", ["amount"], ("", "", [("amount", {"orig": 1.5e10})])),
    (3340, f"<|tool_call>call:shape{{edits:[{{newText:{Q}b{Q},oldText:{Q}a{Q}}}],path:{Q}f.c{Q}}}<tool_call|>",
     ["shape"], ("", "", [("shape", {"edits": [{"newText": "b", "oldText": "a"}], "path": "f.c"})])),
    (3347, f"<|tool_call>call:shape{{count:3,edits:[],headers:{{{Q}accept:lang{Q}:{Q}en{Q},'content-type':{Q}text{Q}}},"
           f"mode:{Q}fast{Q},options:{{b:1,a:[true]}},path:{Q}f{Q}}}<tool_call|>", ["shape"],
     ("", "", [("shape", {"count": 3, "edits": [], "headers": {"accept:lang": "en", "content-type": "text"},
                          "mode": "fast", "options": {"b": 1, "a": [True]}, "path": "f"})])),
    (3353, f"<|tool_call>call:shape{{edits:[],headers:{{\"content-type\":{Q}text{Q}}},path:{Q}f{Q}}}<tool_call|>",
     ["shape"], ("", "", [("shape", {"edits": [], "headers": {"content-type": "text"}, "path": "f"})])),
    (3360, "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<channel|>", [], ("Hello, world!\nWhat's up?", "", [])),
    (3366, "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<|channel>thought\n<channel|>", [],
     ("Hello, world!\nWhat's up?", "", [])),
    (3372, "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<|channel>thought\n<channel|><channel|>", [],
     ("Hello, world!\nWhat's up?", "", [])),
    (3378, "<|channel><|channel>thought\n<channel|>Hello, world!\nWhat's up?", [], ("Hello, world!\nWhat's up?", "", [])),
]

# Shapes llama.cpp reads with the generation prompt in front (b12421 common/chat.cpp:1812): after a tool response with
# reasoning on, Gemma 4's template ends the prompt with "<|channel>thought\n", so the reply starts inside the thought
# and closes it, or goes straight into a call. These run after a tool result (``after_tool``); the same text after a
# user turn is the reply's words. A lone closer after an answer is the stray token llama.cpp drops. Then two calls with
# whitespace between and inside them and keys quoted every way llama.cpp accepts.
OWN_GEMMA4 = [
    ("Checking the clock.<channel|><|tool_call>call:get_time{}<tool_call|>", ["get_time"],
     ("", "Checking the clock.", [("get_time", {})]), True),
    ("Checking the clock.<|tool_call>call:get_time{}<tool_call|>", ["get_time"],
     ("", "Checking the clock.", [("get_time", {})]), True),
    ("It was noon there.<channel|>It is noon.", [], ("It is noon.", "It was noon there.", []), True),
    ("Reading the clock.<channel|>", [], ("", "Reading the clock.", []), True),
    ("<channel|>It is noon.", [], ("It is noon.", "", []), True),
    ("It was noon there.<channel|>It is noon.", [], ("It was noon there.<channel|>It is noon.", "", []), False),
    ("Checking the clock.<|tool_call>call:get_time{}<tool_call|>", ["get_time"],
     ("Checking the clock.", "", [("get_time", {})]), False),
    ("It is noon.<channel|>", [], ("It is noon.", "", []), False),
    ("<|channel><channel|>Answer.", [], ("Answer.", "", []), False),
    ("<|channel>thought\nT<channel|><channel|>Answer.", [], ("Answer.", "T", []), False),
    ("<|tool_call>call:get_time{}<tool_call|><channel|>", ["get_time"], ("", "", [("get_time", {})]), False),
    ("<|tool_call>call:get_time{}<tool_call|><|channel>thought\n<channel|>", ["get_time"],
     ("", "", [("get_time", {})]), False),
    (f"<|tool_call>call:get_time{{{Q}city{Q}:{Q}Paris{Q}}}<tool_call|>\n<|tool_call>call:get_weather{{\"city\":{Q}Oslo"
     f"{Q}, 'days': [1, 2.5, -3e2], opts : {{deep:{{a:null,b:true}}}}}}<tool_call|>", ["get_time", "get_weather"],
     ("", "", [("get_time", {"city": "Paris"}),
               ("get_weather", {"city": "Oslo", "days": [1, 2.5, -300.0], "opts": {"deep": {"a": None, "b": True}}})]),
     False),
]


def _local_lane(tmp_path, monkeypatch, replies):
    """``ask(messages, tools=None, effort="medium", model_role="main") -> (message, payload)``: the built-in lane, as
    Main's own work unless told otherwise, answering with the next of ``replies`` through a stand-in SDK, the payload
    as the lane sent it."""
    from ouroboros import llm_local, local_model, usage_accounting as ua
    from ouroboros.llm import LLMClient

    queue, sent = list(replies), []

    class Response:
        def __init__(self, content):
            self.body = {"choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

        def model_dump(self):
            return copy.deepcopy(self.body)

    def create(**payload):
        sent.append(copy.deepcopy(payload))
        return Response(queue.pop(0))

    client = LLMClient(api_key="unused")
    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(serving_context_evidence=lambda: {}))
    monkeypatch.setattr(llm_local, "local_context_limits", lambda maximum, evidence=None: (0, maximum))
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create))))

    def ask(messages, tools=None, effort="medium", model_role="main"):
        with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="local-gemma4")):
            message, _usage = client.chat(messages=copy.deepcopy(messages), model="local", use_local=True,
                                          max_tokens=64, tools=tools, reasoning_effort=effort, model_role=model_role)
        return message, sent[-1]

    return ask


def _shown(message):
    """``(words, reasoning, calls)`` of what the lane returned: a call's words and reasoning as progress reads them."""
    from ouroboros.llm_messages import DISPLAY_KEY

    if message.get("tool_calls"):
        display = message.get(DISPLAY_KEY) or {}
        return display.get("text", message.get("content") or ""), message.get("reasoning", ""), _calls(message)
    return message.get("content"), message.get("reasoning_content", ""), []


_AFTER_A_TOOL_RESULT = [{"role": "user", "content": "go"}, {"role": "assistant", "content": "", "tool_calls": [
    {"id": "c0", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c0", "content": "12:00"}]


@pytest.mark.parametrize("reply,declared,expected,after_tool",
                         [(*vector[1:], False) for vector in LLAMA_CPP_GEMMA4] + OWN_GEMMA4,
                         ids=[f"test-chat.cpp:{vector[0]}" for vector in LLAMA_CPP_GEMMA4]
                         + [f"own-{i}" for i in range(len(OWN_GEMMA4))])
def test_the_built_in_lane_reads_gemma4_replies_as_llama_cpp_does(tmp_path, monkeypatch, reply, declared, expected,
                                                                  after_tool):
    """Each reply through the lane as Main's own work at effort medium: after a user turn, and for the shapes only a
    prompt left open can make, after a tool result (the lane tells the reader the template opened the thought)."""
    from ouroboros.llm_messages import DISPLAY_KEY

    ask = _local_lane(tmp_path, monkeypatch, [reply])
    rows = _AFTER_A_TOOL_RESULT if after_tool else [{"role": "user", "content": "go"}]
    message, _payload = ask(rows, [_tool(name) for name in {*declared, "get_time"}] if after_tool or declared else None)
    assert _shown(message) == expected
    if message.get("tool_calls"):  # nothing of the reply's markup goes back: its template renders the calls
        assert message["content"] is None and (DISPLAY_KEY in message) is bool(expected[0])


GEMMA4_STAYS_TEXT = [
    "Gemma calls a tool as <|tool_call>call:get_time{}<tool_call|> and then reads the result.",  # quoted in prose
    "Write <|tool_call> first.<|tool_call>call:get_time{}<tool_call|>",  # the first opener starts the calls: a quote
    "<|tool_call>call:get_time{}<tool_call|> Done.",  # text after the calls
    "<|tool_call>call:get_time{}<tool_call|> and <|tool_call>call:get_time{}<tool_call|>",  # text between calls
    f"<|tool_call>call:get_time{{city:{Q}Par",  # cut inside a string
    f"<|tool_call>call:get_time{{city:{Q}Paris{Q}}}",  # no closing marker
    "<|tool_call>get_time{}<tool_call|>",  # no call: keyword
    "<|tool_call>call:get_time<tool_call|>",  # no arguments
    "<|tool_call>call:get_time[1]<tool_call|>",  # arguments that are not an object
    '<|tool_call>call:get_time{"city": "Paris"}<tool_call|>',  # JSON strings are not this notation's
    f"<|tool_call>call:get_time{{city:{Q}a{Q},city:{Q}b{Q}}}<tool_call|>",  # one key twice
    "<|tool_call>call:get_time{n:1e999}<tool_call|>",  # a number JSON cannot carry
    "<|tool_call>call:get_time{city:Paris}<tool_call|>",  # a bare word is no value
    "<|tool_call>call:rm_rf{}<tool_call|>",  # an undeclared name
    "<|tool_call>call:get_time{}<tool_call|><|tool_call>call:rm_rf{}<tool_call|>",  # one undeclared name refuses all
    '<tool_call>\n{"name": "get_time", "arguments": {}}\n</tool_call><|tool_call>call:get_time{}<tool_call|>',  # mixed
    '<|tool_call>call:get_time{}<tool_call|><tool_call>\n{"name": "get_time", "arguments": {}}\n</tool_call>',  # mixed
    "<|channel>thought\nI will call <|tool_call>call:get_time{}<tool_call|> later<channel|>It is noon.",  # ends a thought
]


@pytest.mark.parametrize("reply", GEMMA4_STAYS_TEXT)
def test_a_gemma4_call_that_is_not_whole_declared_and_last_stays_the_replys_text(reply):
    from ouroboros.llm import LLMClient

    msg = {"role": "assistant", "content": reply, "tool_calls": []}
    assert LLMClient._parse_tool_calls_from_content(msg, {"get_time"}) is msg


def test_a_call_counts_only_by_a_name_the_request_declared():
    from ouroboros.llm import LLMClient

    for reply in ("<|tool_call>call:get_time{}<tool_call|>", "<tool_call>\n<function=get_time>\n</function>\n</tool_call>"):
        msg = {"role": "assistant", "content": reply, "tool_calls": []}
        assert LLMClient._parse_tool_calls_from_content(msg, set()) is msg
        assert _calls(LLMClient._parse_tool_calls_from_content(msg, {"get_time"})) == [("get_time", {})]


def test_gemma4_words_before_a_call_reach_progress_as_its_narration():
    """A Gemma 4 call's words have no place in its template's history (it renders content after the tool responses,
    ending the turn), so they live in the display projection, which progress reads as the model's words."""
    from ouroboros.llm import LLMClient
    from ouroboros.loop_messages import _emit_round_progress

    parsed = LLMClient._parse_tool_calls_from_content(
        {"role": "assistant", "content": "Let me check the time.<|tool_call>call:get_time{}<tool_call|>"}, {"get_time"})
    shown, trace = [], {"reasoning_notes": []}
    _emit_round_progress(parsed["content"], parsed, lambda text, **meta: shown.append((text, meta)), trace)
    assert (parsed["content"], _calls(parsed)) == (None, [("get_time", {})])
    assert shown == [("Let me check the time.", {"narration": True})]


def _as_the_vendor_reads(payload):
    """The rows llama-cpp-python 0.3.38's request model keeps (``llama_types.py``): an assistant's content and calls, a
    tool result's call id; and the template arguments the owned server hands the formatter."""
    kept = {"assistant": ("role", "content", "tool_calls"), "tool": ("role", "content", "tool_call_id")}
    rows = [{key: row[key] for key in kept.get(row["role"], ("role", "content")) if key in row}
            for row in payload["messages"]]
    return {"messages": rows, "tools": payload.get("tools"),
            **((payload.get("extra_body") or {}).get("chat_template_kwargs") or {})}


def test_a_parsed_gemma4_call_goes_back_as_the_model_wrote_it_and_the_next_round_continues(tmp_path, monkeypatch):
    """The return path through the lane and the owned server's formatter call: the template is handed the call's
    arguments as an object, so the next prompt holds the call byte for byte as generated (keys sorted, strings in
    the delimiter) where the JSON text would read ``call:read_file{"limit": 20, …}``; its words stay on display only;
    and with nothing added after a result, the next round's prompt continues the last one exactly."""
    from ouroboros.local_model_server import served_formatter_call

    template = served_formatter_call(_vendor_render(GEMMA4_TEMPLATE))
    first = f"<|tool_call>call:read_file{{limit:20,path:{Q}/tmp/a b,c}}.txt{Q}}}<tool_call|>"
    second = f"<|tool_call>call:read_file{{path:{Q}заметки/a.md{Q}}}<tool_call|>"
    ask = _local_lane(tmp_path, monkeypatch, [f"Let me read it.{first}", second, "Both are read."])
    tools = [_tool("read_file", {"path": {"type": "string"}, "limit": {"type": "integer"}})]
    rows, prompts = [{"role": "user", "content": "Read both files."}], []
    for result in ("one", "two", None):
        message, payload = ask(rows, tools, effort="none")
        prompts.append(template(None, **_as_the_vendor_reads(payload)))
        if result is not None:
            rows += [message, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": result}]
    response = f"<|tool_response>response:read_file{{value:{Q}one{Q}}}<tool_response|>"
    assert prompts[1].endswith("<|turn>model\n" + first + response)
    assert prompts[2].startswith(prompts[1] + second)


def test_a_template_that_interpolates_the_arguments_prints_the_json_it_printed_before(tmp_path):
    """Objects go first, but print as their JSON text (``ReplayedArguments``): a template that interpolates
    ``{{ function.arguments }}`` renders the JSON the wire carried, not a Python dict, while one that reads keys gets
    the mapping (review gtc-r1, Astra #7; on the council's 173 templates none renders worse than with the text)."""
    from ouroboros.llm import LLMClient
    from ouroboros.local_model_server import served_formatter_call

    printing, keyed = tmp_path / "printing.jinja", tmp_path / "keyed.jinja"
    printing.write_text('{% for m in messages %}{% if m.tool_calls %}<tool_call>{"name": '
                        '"{{ m.tool_calls[0].function.name }}", "arguments": {{ m.tool_calls[0].function.arguments }}}'
                        '</tool_call>{% endif %}{% endfor %}', encoding="utf-8")
    keyed.write_text("{% for m in messages %}{% if m.tool_calls %}{% for k, v in m.tool_calls[0].function.arguments"
                     "|items %}{{ k }}={{ v }};{% endfor %}{% endif %}{% endfor %}", encoding="utf-8")
    args = {"enabled": True, "path": "заметки/a.md"}
    rows = [{"role": "user", "content": "U"}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "abc", "type": "function", "function": {"name": "get_time", "arguments": json.dumps(args)}}]}]
    printed = served_formatter_call(_vendor_render(printing))(None, messages=rows)
    assert printed == '<tool_call>{"name": "get_time", "arguments": ' + json.dumps(args) + '}</tool_call>'
    assert _calls(LLMClient._parse_tool_calls_from_content({"content": printed}, {"get_time"})) == [("get_time", args)]
    assert served_formatter_call(_vendor_render(keyed))(None, messages=rows) == "enabled=True;path=заметки/a.md;"


def test_with_reasoning_on_the_thought_the_template_opens_is_read_and_each_call_goes_back_whole(tmp_path, monkeypatch):
    """Effort medium asks Gemma 4's template to reason: it opens the system turn with ``<|think|>`` and, after a tool
    response, ends the prompt inside a thought the reply then closes. That thought is the call's reasoning, and the
    call itself goes back as written."""
    from ouroboros.local_model_server import served_formatter_call

    template = served_formatter_call(_vendor_render(GEMMA4_TEMPLATE))
    first = f"<|tool_call>call:read_file{{path:{Q}a.md{Q}}}<tool_call|>"
    second = f"<|tool_call>call:read_file{{path:{Q}b.md{Q}}}<tool_call|>"
    ask = _local_lane(tmp_path, monkeypatch, [f"<|channel>thought\nFirst a.md.<channel|>{first}",
                                              f"Now b.md.<channel|>{second}", "Both are read."])
    tools = [_tool("read_file", {"path": {"type": "string"}})]
    rows, prompts, replies = [{"role": "user", "content": "Read both files."}], [], []
    for result in ("one", "two", None):
        message, payload = ask(rows, tools, effort="medium")
        prompts.append(template(None, **_as_the_vendor_reads(payload)))
        replies.append(message)
        if result is not None:
            rows += [message, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": result}]
    assert prompts[0].startswith("<bos><|turn>system\n<|think|>\n")
    assert prompts[1].endswith(f"<|tool_response>response:read_file{{value:{Q}one{Q}}}<tool_response|>"
                               "<|channel>thought\n")
    assert [(_shown(message)[1:]) for message in replies[:2]] == [
        ("First a.md.", [("read_file", {"path": "a.md"})]), ("Now b.md.", [("read_file", {"path": "b.md"})])]
    assert first in prompts[1] and second in prompts[2]


def test_in_the_loops_shape_the_next_prompt_continues_the_last_and_the_call_follows_as_written(tmp_path, monkeypatch):
    """Every loop round ends in a user row (the round's facts), so the template opens no thought and renders no past
    one: with Main reasoning, the next prompt starts with the last, then the call exactly as the model wrote it; only
    the thought before it is evaluated again (review gtc-r1: Astra #8, Fable F5)."""
    from ouroboros.local_model_server import served_formatter_call

    template = served_formatter_call(_vendor_render(GEMMA4_TEMPLATE))
    call = f"<|tool_call>call:read_file{{path:{Q}a.md{Q}}}<tool_call|>"
    ask = _local_lane(tmp_path, monkeypatch, [f"<|channel>thought\nRead a.md first.<channel|>{call}", "Done."])
    tools = [_tool("read_file", {"path": {"type": "string"}})]
    rows = [{"role": "user", "content": "Read a.md."}, {"role": "user", "content": "[facts of round 1]"}]
    message, payload = ask(rows, tools, effort="medium")
    first = template(None, **_as_the_vendor_reads(payload))
    rows += [message, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "alpha"},
             {"role": "user", "content": "[facts of round 2]"}]
    _message, payload = ask(rows, tools, effort="medium")
    second = template(None, **_as_the_vendor_reads(payload))
    assert first.endswith("<|turn>model\n") and second.startswith(first + call)
    assert message["reasoning"] == "Read a.md first." and "Read a.md first." not in second


def test_setups_test_reads_a_gemma4_call_in_the_mode_main_works_in(monkeypatch, tmp_path):
    """The Settings and setup Test reads its tool-call reply through the lane's own reader, and asks it in Main's mode:
    the template switch at the owner's working effort (true at medium, false at none), so a Gemma 4 call passes as
    Main gets it, after a thought, with or without the empty channel Gemma 4 may write first."""
    from ouroboros import config, llm_attempt, settings_scales
    from ouroboros import model_concurrency as mc
    from ouroboros.local_model_probe import run_tool_calling_test

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TOTAL_BUDGET", "10")
    monkeypatch.delenv("OUROBOROS_MODEL_MAX_CONCURRENCY", raising=False)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    mc.reset_for_tests()
    sent = []
    for effort, switch, call in (
            ("medium", True, "<|channel>thought\nThe tool tells the time.<channel|><|tool_call>call:get_time{}<tool_call|>"),
            ("medium", True, "<|tool_call>call:get_time{}<tool_call|>"),
            ("none", False, "<|channel>thought\n<channel|><|tool_call>call:get_time{}<tool_call|>")):
        monkeypatch.setattr(settings_scales, "effort_range", lambda settings=None, effort=effort: {
            "min": "low", "recommended": effort, "max": "high"})

        class Completions:
            def create(self, **payload):
                sent.append(payload)
                message = SimpleNamespace(content=call if payload.get("tools") else "Hello", tool_calls=None)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                                       usage=SimpleNamespace(completion_tokens=1))

        class FakeOpenAI:
            def __init__(self, **_kwargs):
                self.chat = SimpleNamespace(completions=Completions())

        monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=FakeOpenAI))
        result = run_tool_calling_test(8766)
        assert (result["tool_call_ok"], result["success"], result["details"]) == (True, True, "All tests passed")
        chat, tool = sent[-2:]
        assert "extra_body" not in chat and tool["extra_body"] == {"chat_template_kwargs": {"enable_thinking": switch}}


# --- Reasoning only where the grammar puts it; calls only outside quotations (review gtc-r1, 2026-12-02) ------------

GCALL = "<|tool_call>call:get_time{}<tool_call|>"
QCALL = '<tool_call>{"name": "get_time", "arguments": {}}</tool_call>'


@pytest.mark.parametrize("reply,effort,expected", [
    # Qwen 3.5 reasoning the template opened, which names a Gemma 4 marker before its own closing line.
    ("Gemma closes a thought with <channel|> after its reasoning.\n</think>\n\nThe closer is `<channel|>`.", "medium",
     ("The closer is `<channel|>`.", "Gemma closes a thought with <channel|> after its reasoning.")),
    ("Gemma writes <|channel>thought before its answer.\n</think>\n\nAnswer: it opens a channel.", "medium",
     ("Answer: it opens a channel.", "Gemma writes <|channel>thought before its answer.")),
    ("I am checking the spelling `<|channel>`.\n</think>\nFinal answer.", "medium",
     ("Final answer.", "I am checking the spelling `<|channel>`.")),
    # Answers without reasoning that name a marker, in prose, in code or inside JSON.
    ("Gemma 4 ends a thought with `<channel|>`; that is all.", "none",
     ("Gemma 4 ends a thought with `<channel|>`; that is all.", "")),
    ("Gemma ends a thought with <channel|> and then answers.", "none",
     ("Gemma ends a thought with <channel|> and then answers.", "")),
    ('{"summary": "The reader ends a thought at <channel|> and reads on.", "files": ["a.py"]}', "none",
     ('{"summary": "The reader ends a thought at <channel|> and reads on.", "files": ["a.py"]}', "")),
    ("```\nanswer = text.split('<channel|>')[1]\n```", "none", ("```\nanswer = text.split('<channel|>')[1]\n```", "")),
], ids=["qwen-names-closer", "qwen-names-opener", "qwen-names-opener-in-code", "code", "prose", "json", "fence"])
def test_a_plain_answer_that_names_a_gemma4_marker_reads_as_it_did_before(tmp_path, monkeypatch, reply, effort,
                                                                         expected):
    """On every shipped (Qwen) preset an answer that merely names Gemma 4's channel markers is read as before this
    reader existed (``_split_leading_reasoning``): reasoning only where its grammar puts it, never cut at a mention."""
    ask = _local_lane(tmp_path, monkeypatch, [reply])
    message, _payload = ask([{"role": "user", "content": "go"}], effort=effort)
    assert (message["content"], message.get("reasoning_content", "")) == expected
    if expected[0].startswith("{"):
        json.loads(message["content"])


@pytest.mark.parametrize("raw", [
    '<|tool_call>call:unlisted{note:<|"|>before<channel|>after<|"|>}<tool_call|>',
    '<tool_call>' + json.dumps({"name": "unlisted", "arguments": {"note": "before<channel|>after"}}) + '</tool_call>',
], ids=["gemma", "qwen"])
def test_a_refused_call_keeps_its_whole_text(tmp_path, monkeypatch, raw):
    ask = _local_lane(tmp_path, monkeypatch, [raw])
    message, _payload = ask([{"role": "user", "content": "Describe this notation."}], [_tool("get_time")])
    assert (_calls(message), message["content"], message.get("reasoning_content")) == ([], raw, None)


@pytest.mark.parametrize("layout", ["> ", "    ", "```\n", "> Note:\n> "],
                         ids=["blockquote", "indented-code", "open-fence", "quoted-paragraph"])
@pytest.mark.parametrize("call", [GCALL, QCALL], ids=["gemma", "qwen"])
def test_a_call_that_markdown_quotes_stays_text(call, layout):
    from ouroboros.llm import LLMClient

    msg = {"role": "assistant", "content": "Example from the manual.\n\n" + layout + call}
    assert LLMClient._parse_tool_calls_from_content(msg, {"get_time"}) is msg
    plain = {"role": "assistant", "content": "Let me check.\n" + call}  # words then a call: a call
    assert _calls(LLMClient._parse_tool_calls_from_content(plain, {"get_time"})) == [("get_time", {})]


@pytest.mark.parametrize("reply", [QCALL + "<channel|>" + GCALL, GCALL + "\n</think>\n" + QCALL],
                         ids=["qwen-then-gemma", "gemma-then-qwen"])
def test_a_whole_call_of_the_other_grammar_before_the_calls_keeps_the_text(tmp_path, monkeypatch, reply):
    """No closer turns the first of two grammars' calls into reasoning so that the second runs alone."""
    ask = _local_lane(tmp_path, monkeypatch, [reply])
    message, _payload = ask([{"role": "user", "content": "test"}], [_tool("get_time")])
    assert (_calls(message), message.get("reasoning")) == ([], None)


@pytest.mark.parametrize("reply,declared,words", [
    ("Use <|tool_call> no.\n" + QCALL, "get_time", "Use <|tool_call> no."),
    ('Replace `<tool_call>` here.<|tool_call>call:edit_file{path:<|"|>a.py<|"|>}<tool_call|>', "edit_file",
     "Replace `<tool_call>` here."),
], ids=["qwen-call", "gemma-call"])
def test_the_other_grammars_marker_named_in_the_words_is_words(reply, declared, words):
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import DISPLAY_KEY

    parsed = LLMClient._parse_tool_calls_from_content({"role": "assistant", "content": reply}, {declared})
    assert [name for name, _ in _calls(parsed)] == [declared]
    assert (parsed["content"] or parsed[DISPLAY_KEY]["text"]) == words


def test_a_marker_quoted_inside_a_closed_thought_is_the_thoughts_own_words(tmp_path, monkeypatch):
    thought = "The manual spells it `<|tool_call>`."
    ask = _local_lane(tmp_path, monkeypatch, ["<|channel>thought\n" + thought + "\n<channel|>" + GCALL])
    message, _payload = ask([{"role": "user", "content": "What time is it?"}], [_tool("get_time")])
    assert (_calls(message), message["reasoning"]) == ([("get_time", {})], thought)


def test_qwen_words_keep_a_literal_think_example_and_a_call_cut_short_reasoning_is_reasoning():
    from ouroboros.llm import LLMClient

    prose = "In XML, `<think>sample</think>` is literal."
    parsed = LLMClient._parse_tool_calls_from_content({"content": prose + "\n" + QCALL}, {"get_time"})
    assert (_calls(parsed), parsed["content"], parsed.get("reasoning")) == ([("get_time", {})], prose, None)
    for reply in ("plan it</think>" + QCALL, "<think>plan it\n" + QCALL):  # closed on its line; never closed
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"get_time"})
        assert (_calls(parsed), parsed["content"], parsed["reasoning"]) == ([("get_time", {})], None, "plan it")


@pytest.mark.parametrize("call", [GCALL, QCALL], ids=["gemma", "qwen"])
def test_a_request_that_forbids_tools_gets_its_text_whole(tmp_path, monkeypatch, call):
    """``tool_choice`` none with tools in the catalog: the reply is text, as llama.cpp reads it (b12421 gemma4.cpp:354)."""
    from ouroboros import llm_local, local_model, usage_accounting as ua
    from ouroboros.llm import LLMClient

    sent = []
    client = LLMClient(api_key="unused")
    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(serving_context_evidence=lambda: {}))
    monkeypatch.setattr(llm_local, "local_context_limits", lambda maximum, evidence=None: (0, maximum))
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **payload: sent.append(payload) or SimpleNamespace(model_dump=lambda: {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": call}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}})))))
    for choice, calls in (("none", []), ("auto", [("get_time", {})])):
        with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="tool-choice")):
            message, _usage = client.chat(messages=[{"role": "user", "content": "Give the notation."}], model="local",
                                          use_local=True, tools=[_tool("get_time")], tool_choice=choice, max_tokens=64)
        assert (sent[-1]["tool_choice"], _calls(message), message["content"]) == (
            choice, calls, call if choice == "none" else None)


@pytest.mark.parametrize("reply", [
    "<channel|> " * 32000,  # a looping small model's stray closers
    "Answer" + "<channel|>" * 32000,
    "<|channel>thought x<channel|>" * 32000 + "Answer",
    "<|channel>thought x<channel|>" * 32000 + "<|tool_call>call:get_time{}<tool_call|>",
    "x" + "<|channel>thought\n<channel|>" * 32000,
    "<|channel>thought" + " " * 300000 + "x",
    "`<channel|>` " * 32000 + "<channel|>Answer",
    "Use <|tool_call> now. " * 32000,
    "<|tool_call>call: x " * 20000 + "<|tool_call>call:get_time{}<tool_call|>",
    "<tool_call> x " * 20000 + '<tool_call>{"name": "get_time", "arguments": {}}</tool_call>',
    "<|tool_call>call:get_time{}<tool_call|>" * 20000,
    "<|tool_call>call:get_time{a:" + "[" * 5000 + "]" * 5000 + "}<tool_call|>",  # past the recursion limit: text
    "<think>" * 8000,  # Qwen: an opener looping unclosed (the wrapper chain is read from the head once)
    "<reasoning>" * 8000,
], ids=["stray-closers", "answer-then-closers", "thoughts", "thoughts-then-call", "empty-thoughts",
        "open-thought-then-spaces", "closers-in-code", "quoted-openers", "named-gemma-calls", "named-qwen-calls", "calls",
        "deep-array", "unclosed-think", "unclosed-reasoning"])  # a whole parameter as the id outgrows Windows' limit
@pytest.mark.parametrize("thought_open", [False, True], ids=["after-user", "after-tool"])
def test_local_replies_are_read_in_linear_time(reply, thought_open):
    """The reader peels channels, finds markers and parses values by index, never by repeated slicing, searching or
    backtracking, so a looping small model's output costs one pass. The budget is this process's CPU time."""
    import time

    from ouroboros.llm import LLMClient
    from ouroboros.local_reply_grammar import read_answer

    for read in (lambda text: read_answer(text, thought_open=thought_open),
                 lambda text: LLMClient._parse_tool_calls_from_content({"content": text}, {"get_time"},
                                                                       thought_open=thought_open)):
        began = time.process_time()
        read(reply)
        assert time.process_time() - began < 0.5


def test_build_local_candidate_normalizes_malformed_historical_arguments_for_qwen_jinja():
    """Outbound local candidate normalizes malformed/NaN/non-dict historical arguments so Qwen3.5+
    Jinja templates iterating arguments|items never crash, while canonical history stays untouched."""
    import copy
    from ouroboros.llm import LLMClient
    from ouroboros.local_model_server import object_tool_arguments

    valid_raw = '{"path": "a.py",  "limit": 3}'
    history = [
        {"role": "user", "content": "read"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": valid_raw}},
            {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "cut'}},
            {"id": "c3", "type": "function", "function": {"name": "read_file", "arguments": '{"n": NaN}'}},
            {"id": "c4", "type": "function", "function": {"name": "read_file", "arguments": "[1, 2]"}},
        ]},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "tool", "tool_call_id": "c2", "content": "TOOL_ARG_ERROR"},
        {"role": "tool", "tool_call_id": "c3", "content": "TOOL_ARG_ERROR"},
        {"role": "tool", "tool_call_id": "c4", "content": "TOOL_ARG_ERROR"},
    ]
    before = copy.deepcopy(history)
    _target, candidate = LLMClient(api_key="unused")._build_local_candidate(history, None, 256, "auto")
    assert history == before
    calls = candidate["messages"][1]["tool_calls"]
    assert calls[0]["function"]["arguments"] == valid_raw
    assert json.loads(calls[1]["function"]["arguments"]) == {"raw": '{"path": "cut'}
    assert json.loads(calls[2]["function"]["arguments"]) == {"raw": '{"n": NaN}'}
    assert json.loads(calls[3]["function"]["arguments"]) == {"value": [1, 2]}
    converted = object_tool_arguments(candidate["messages"])
    assert all(isinstance(c["function"]["arguments"], dict) for c in converted[1]["tool_calls"])
