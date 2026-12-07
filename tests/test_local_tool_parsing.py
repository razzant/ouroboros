import contextlib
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
        """A call on its own line after the reply's words runs; the words stay the reply's (review nv-r13)."""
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

        self.assertEqual(parsed["content"], "Sure, I will use the tool now.")
        self.assertEqual(parsed["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(msg["tool_calls"], [])  # the reply it was read from stays as it came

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
    """Tests for LLMClient._strip_reasoning_wrappers."""

    def test_strips_think_block(self):
        from ouroboros.llm import LLMClient
        text = "<think>let me reason</think>\n<tool_call>{}</tool_call>"
        cleaned, reasoning = LLMClient._strip_reasoning_wrappers(text)
        self.assertNotIn("<think>", cleaned)
        self.assertEqual(reasoning, "let me reason")
        self.assertIn("<tool_call>", cleaned)

    def test_strips_reasoning_block(self):
        from ouroboros.llm import LLMClient
        text = "<reasoning>deep thoughts</reasoning>\n<tool_call>{}</tool_call>"
        cleaned, reasoning = LLMClient._strip_reasoning_wrappers(text)
        self.assertNotIn("<reasoning>", cleaned)
        self.assertEqual(reasoning, "deep thoughts")

    def test_no_wrapper_returns_unchanged(self):
        from ouroboros.llm import LLMClient
        text = "<tool_call>{}</tool_call>"
        cleaned, reasoning = LLMClient._strip_reasoning_wrappers(text)
        self.assertEqual(cleaned, text)
        self.assertEqual(reasoning, "")

    def test_multiple_think_blocks_concatenated(self):
        from ouroboros.llm import LLMClient
        text = "<think>first</think><think>second</think><tool_call>{}</tool_call>"
        cleaned, reasoning = LLMClient._strip_reasoning_wrappers(text)
        self.assertIn("first", reasoning)
        self.assertIn("second", reasoning)
        self.assertNotIn("<think>", cleaned)

    def test_empty_think_block(self):
        from ouroboros.llm import LLMClient
        text = "<think></think><tool_call>{}</tool_call>"
        cleaned, reasoning = LLMClient._strip_reasoning_wrappers(text)
        self.assertEqual(reasoning, "")
        self.assertIn("<tool_call>", cleaned)

    def test_case_insensitive(self):
        from ouroboros.llm import LLMClient
        text = "<THINK>reasoning</THINK><tool_call>{}</tool_call>"
        cleaned, reasoning = LLMClient._strip_reasoning_wrappers(text)
        self.assertEqual(reasoning, "reasoning")
        self.assertNotIn("<THINK>", cleaned)

    def test_think_blocks_after_the_leading_pair_are_removed_exactly(self):
        """The leading split takes only the first pair, so the other two reach the scanner, whose second pass keeps
        just the space between them, as written (nothing is trimmed). A pass sliced from the wrong offset would put an
        earlier block back."""
        from ouroboros.llm import LLMClient
        text = "<think>a</think><think>b</think> <think>c</think><tool_call>{}</tool_call>"
        self.assertEqual(LLMClient._strip_reasoning_wrappers(text), (" <tool_call>{}</tool_call>", "a\n\nb\n\nc"))

    def test_prose_between_reasoning_blocks_stays_before_the_call(self):
        """The scanner's second pass keeps the text between two blocks in its place."""
        from ouroboros.llm import LLMClient
        text = "<reasoning>a</reasoning>x<reasoning>b</reasoning>\n<tool_call>{}</tool_call>"
        self.assertEqual(LLMClient._strip_reasoning_wrappers(text), ("x\n<tool_call>{}</tool_call>", "a\n\nb"))

    def test_repeated_unclosed_reasoning_openers_are_linear(self):
        import time
        from ouroboros.llm import LLMClient

        for opener in ("<think>", "<reasoning>"):
            text = opener * 25_000
            start = time.process_time()
            cleaned, reasoning = LLMClient._strip_reasoning_wrappers(text)
            elapsed = time.process_time() - start
            self.assertEqual(cleaned, text)
            self.assertEqual(reasoning, "")
            self.assertLess(elapsed, 2.0)

    def test_trailing_unclosed_openers_after_closed_block_are_linear(self):
        import time
        from ouroboros.llm import LLMClient

        tail = "<think>" * 25_000
        text = f"<think>ok</think>{tail}"
        start = time.process_time()
        cleaned, reasoning = LLMClient._strip_reasoning_wrappers(text)
        elapsed = time.process_time() - start
        self.assertEqual(cleaned, tail)
        self.assertEqual(reasoning, "ok")
        self.assertLess(elapsed, 2.0)

    def test_unicode_expanding_lowercase_before_closed_block_stays_linear(self):
        """The leading split takes the <think> pair, so the closed <reasoning> block reaches the scanner, which resumes
        after it into the unclosed tail, where a shortcut for replies without a closing tag would stay quadratic. "İ"
        lowercases to two code points, so offsets read from a lowercased copy would cut the wrong text."""
        import time
        from ouroboros.llm import LLMClient

        block = "İ" * 20_000
        tail = "<reasoning>" * 25_000
        text = "<think>" + block + "</think><reasoning>" + block + "</reasoning>" + tail
        start = time.process_time()
        cleaned, reasoning = LLMClient._strip_reasoning_wrappers(text)
        elapsed = time.process_time() - start
        self.assertEqual(cleaned, tail)
        self.assertEqual(reasoning, block + "\n\n" + block)
        self.assertLess(elapsed, 2.0)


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

    def test_repeated_unclosed_xml_parameter_tags_are_linear(self):
        import time
        from ouroboros.llm import LLMClient

        valid = "<tool_call><function=f><parameter=a>1</parameter></function></tool_call>"
        for lead in ("", valid):
            for prefix in ("", "<parameter=ok>1</parameter>"):
                for bad in ("<parameter=a>", "<parameter=a", "<parameter="):
                    content = lead + "<tool_call><function=f>" + prefix + (bad * 25_000) + "</function></tool_call>"
                    msg = {"content": content, "tool_calls": []}
                    start = time.process_time()
                    parsed = LLMClient._parse_tool_calls_from_content(msg, {"f"})
                    elapsed = time.process_time() - start
                    # One refused block refuses the whole reply, a valid call before it included.
                    self.assertIs(parsed, msg)
                    self.assertEqual(msg, {"content": content, "tool_calls": []})
                    self.assertLess(elapsed, 2.0)

        nested = "<tool_call><function=f>" + ("<parameter=a>" * 25_000) + "</parameter></function></tool_call>"
        start = time.process_time()
        parsed_nested = LLMClient._parse_tool_calls_from_content({"content": nested, "tool_calls": []}, {"f"})
        self.assertLess(time.process_time() - start, 2.0)
        # The first opener opens the value and the first closer ends it: the openers between are its text.
        self.assertIsNone(parsed_nested["content"])
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"]))
                          for c in parsed_nested["tool_calls"]], [("f", {"a": "<parameter=a>" * 24_999})])

        unclosed_fn = "<tool_call><function=f</function></tool_call>"
        msg = {"content": unclosed_fn, "tool_calls": []}
        self.assertIs(LLMClient._parse_tool_calls_from_content(msg, {"f"}), msg)
        self.assertEqual(msg, {"content": unclosed_fn, "tool_calls": []})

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

    def test_words_without_a_thought_before_a_call_stay_its_content(self):
        """Words that are no reasoning are never taken for it: they stay the reply's content beside the call."""
        from ouroboros.llm import LLMClient

        msg = {
            "content": (
                "Sure, I'll do that now.\n"
                '<tool_call>\n{"name": "read_file", "arguments": {"path": "f.py"}}\n</tool_call>'
            ),
            "tool_calls": [],
        }
        parsed = LLMClient._parse_tool_calls_from_content(msg, {"read_file"})

        self.assertEqual((parsed["content"], parsed.get("reasoning")), ("Sure, I'll do that now.", None))
        self.assertEqual(json.loads(parsed["tool_calls"][0]["function"]["arguments"]), {"path": "f.py"})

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

    def test_crlf_unicode_spaces_and_a_repeated_key_read_as_before(self):
        from ouroboros.llm import LLMClient

        # Only one LF leaves each side of a value, so a CR stays its text. A Unicode space between parts separates
        # them, inside a value it is text, inside a name it refuses the reply. A repeated key keeps its last value.
        reply = ("<tool_call>\r\n<function=f>\r\n<parameter=a>\r\n1\r\n</parameter>\u3000"
                 "<parameter=b>x</parameter>\u2028<parameter=путь>\nфайл\u00a0📄\n</parameter>\r\n"
                 "<parameter=b>\ny\n</parameter>\r\n</function>\r\n</tool_call>")
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"f"})
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"]))
                          for c in parsed["tool_calls"]], [("f", {"a": "\r\n1\r", "b": "y", "путь": "файл\u00a0📄"})])
        for reply in ("<tool_call><function=f\u3000></function></tool_call>",
                      "<tool_call><function=f><parameter=a\u00a0b>1</parameter></function></tool_call>"):
            msg = {"content": reply, "tool_calls": []}
            self.assertIs(LLMClient._parse_tool_calls_from_content(msg), msg, reply)

    def test_reasoning_that_only_closes_does_not_hide_a_json_call(self):
        from ouroboros.llm import LLMClient

        reply = "I should look first.\n</think>\n<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a\"}}\n</tool_call>"
        parsed = LLMClient._parse_tool_calls_from_content({"content": reply}, {"read_file"})
        self.assertEqual(parsed["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(parsed["reasoning"], "I should look first.")

    def test_words_between_or_after_calls_keep_the_reply_text(self):
        from ouroboros.llm import LLMClient

        call = "<tool_call>\n<function=get_time>\n</function>\n</tool_call>"
        for reply in (f"{call}\nAnd then:\n{call}", f"{call} done", f"Sure, here it is.\n{call} done"):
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

    def test_a_replayed_call_goes_as_text_unless_the_template_fails_on_it_or_its_text_render_drops_the_arguments(self):
        """A replayed call's arguments reach the template as the JSON text the OpenAI wire carries, as on the target,
        and as the object it encodes only if the template fails on that text (Qwen3.8's iterates them). A template
        whose control renders show the argument only in the object (#4775: Qwen3.5's and Qwen3.6's print a text's as
        ``<function=…>`` with no parameter) gets ``ReplayedArguments`` first, and the text only if it fails on that
        object; one that shows it in neither form, or fails on the object, keeps the text (review qr-r2, Astra)."""
        from ouroboros.local_model_server import ReplayedArguments, object_tool_arguments, served_formatter_call

        text = '{"path": "README.md", "limit": 3}'
        history = [{"role": "user", "content": "read it"},
                   {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": {
                       "name": "read_file", "arguments": text}}]},
                   {"role": "tool", "tool_call_id": "c0", "content": "one"}]
        seen = []

        def noted(messages):  # the first call's arguments as the template gets them; this request's are noted
            function = messages[1]["tool_calls"][0]["function"]
            if function["name"] == "read_file":
                seen.append(function["arguments"])
            return function["arguments"]

        def iterating(_self, *, messages, **kwargs):  # a Qwen3.5+ template: tool_call.arguments|items
            if not isinstance(noted(messages), dict):
                raise TypeError("Can only get item pairs from a mapping.")
            return "rendered"

        def printing(_self, *, messages, **kwargs):  # a template that writes the arguments as they are
            return f"rendered {noted(messages)}"

        def dropping(_self, *, messages, **kwargs):  # Qwen3.5's: a call whose arguments are text prints none of them
            arguments = noted(messages)
            return "rendered " + (" ".join(map(str, arguments.values())) if isinstance(arguments, dict) else "")

        def silent(_self, *, messages, **kwargs):  # prints no arguments in either form
            noted(messages)
            return "rendered"

        def dropping_and_text_only(_self, *, messages, **kwargs):  # prints no text's arguments, fails on an object
            if not isinstance(noted(messages), str):
                raise TypeError("can only concatenate str")
            return "rendered"

        self.assertEqual(served_formatter_call(iterating)(None, messages=history), "rendered")
        self.assertEqual(seen, [text, {"path": "README.md", "limit": 3}])
        self.assertIs(type(seen[1]), dict)  # the target's retry, unchanged
        seen.clear()
        self.assertEqual(served_formatter_call(printing)(None, messages=history), f"rendered {text}")
        self.assertEqual(seen, [text])
        seen.clear()
        self.assertEqual(served_formatter_call(dropping)(None, messages=history), "rendered README.md 3")
        self.assertEqual([(type(value), value, str(value)) for value in seen],
                         [(ReplayedArguments, {"path": "README.md", "limit": 3}, text)])
        seen.clear()
        self.assertEqual(served_formatter_call(dropping_and_text_only)(None, messages=history), "rendered")
        self.assertEqual(seen, [text])
        seen.clear()
        self.assertEqual(served_formatter_call(silent)(None, messages=history), "rendered")
        self.assertEqual(seen, [text])
        self.assertEqual(history[1]["tool_calls"][0]["function"]["arguments"], text)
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

        class RouteErrorHandler:
            def error_message_wrapper(self, error, body=None):
                return 500, {"message": str(error)}

        served = []
        package, chat_format = types.ModuleType("llama_cpp"), types.ModuleType("llama_cpp.llama_chat_format")
        server_package, server_main = types.ModuleType("llama_cpp.server"), types.ModuleType("llama_cpp.server.__main__")
        server_errors, fastapi = types.ModuleType("llama_cpp.server.errors"), types.ModuleType("fastapi")
        exceptions = types.ModuleType("fastapi.exceptions")
        chat_format.Jinja2ChatFormatter, package.llama_chat_format = Formatter, chat_format
        chat_format.chat_formatter_to_chat_completion_handler = lambda chat_formatter: chat_formatter
        server_errors.RouteErrorHandler, server_package.errors = RouteErrorHandler, server_errors
        exceptions.RequestValidationError, fastapi.exceptions = type("RequestValidationError", (Exception,), {}), exceptions
        server_main.create_app = lambda *a, **k: None
        server_main.main = lambda: served.append((getattr(Formatter.__call__, "_ouroboros_served_call", False), getattr(
            RouteErrorHandler.error_message_wrapper, "_ouroboros_validation_refusal", False)))
        package.server, server_package.__main__ = server_package, server_main
        names = ("llama_cpp", "llama_cpp.llama_chat_format", "llama_cpp.server", "llama_cpp.server.__main__",
                 "llama_cpp.server.errors", "fastapi", "fastapi.exceptions")
        saved = {name: sys.modules.get(name) for name in names}
        sys.modules.update(dict(zip(names, (package, chat_format, server_package, server_main, server_errors, fastapi,
                                            exceptions))))
        try:
            local_model_server.main()
            self.assertEqual(served, [(True, True)],
                             "the vendor server starts with the retry and the validation refusal already in place")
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


# ---------------------------------------------------------------------------------------------------------------------
# Gemma 4 on the built-in model: a reply in its grammar from its first marker, read whole (``local_reply_grammar``)
# ---------------------------------------------------------------------------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures" / "local_reasoning"
GEMMA4_TEMPLATE = FIXTURES / "unsloth-gemma-4-12b-it-chat-template.jinja"
GOOGLE_GEMMA4_TEMPLATE = FIXTURES / "llama-cpp-google-gemma-4-31B-it-chat-template.jinja"
QWEN35_TEMPLATE = FIXTURES / "llama-b12421-qwen35-9b-chat-template.jinja"
QWEN_TEMPLATES = {name: FIXTURES / f"{file}-chat-template.jinja" for name, file in (
    ("stand-qwen3.5-9b", "llama-b12421-qwen35-9b"), ("qwen35-9b", "unsloth-qwen3.5-9b"),
    ("qwen38-27b", "unsloth-qwen3.8-27b"), ("qwen36-35b-a3b", "unsloth-qwen3.6-35b-a3b"))}
Q = '<|"|>'  # Gemma 4's string delimiter
GCALL = "<|tool_call>call:get_time{}<tool_call|>"
QCALL = '<tool_call>{"name": "get_time", "arguments": {}}</tool_call>'


def _tool(name, properties=None):
    return {"type": "function", "function": {"name": name, "description": f"The {name} tool.",
                                             "parameters": {"type": "object", "properties": properties or {}}}}


def _calls(message):
    return [(call["function"]["name"], json.loads(call["function"]["arguments"]))
            for call in message.get("tool_calls") or []]


def _shown(message):
    """``(words, reasoning, calls)`` of a read reply: an answer's reasoning or a call's, as progress reads them."""
    return (message.get("content") or "", message.get("reasoning_content") or message.get("reasoning") or "",
            _calls(message))


def _read(reply, declared=("get_time",), **kwargs):
    """``_shown`` of ``reply`` read by the Gemma 4 reader alone, or None where it does not engage."""
    from ouroboros.local_reply_grammar import read_gemma4_reply

    message = read_gemma4_reply({"role": "assistant", "content": reply}, [_tool(name) for name in declared], **kwargs)
    return None if message is None else _shown(message)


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


def _as_the_vendor_reads(payload):
    """The rows llama-cpp-python 0.3.38's request model keeps (``llama_types.py``): an assistant's content and calls, a
    tool result's call id; and the template arguments the owned server hands the formatter."""
    kept = {"assistant": ("role", "content", "tool_calls"), "tool": ("role", "content", "tool_call_id")}
    rows = [{key: row[key] for key in kept.get(row["role"], ("role", "content")) if key in row}
            for row in payload["messages"]]
    return {"messages": rows, "tools": payload.get("tools"),
            **((payload.get("extra_body") or {}).get("chat_template_kwargs") or {})}


def _local_lane(tmp_path, monkeypatch, replies, template=None):
    """``ask(messages, tools=None, effort="medium", model_role="main", tool_choice="auto") -> (message, payload)``: the
    built-in lane, as Main's own work unless told otherwise, answering with the next of ``replies`` through a stand-in
    SDK, the payload as the lane sent it. A reply is a text, the whole message a server returned, or the SDK's own
    parsed response (its ``model_dump()`` is what the lane reads). ``ask.usages`` keeps each answer's usage and
    ``ask.counted`` each candidate the stand-in server counted. With ``template`` a stand-in owned server counts every
    candidate exactly, rendering it through that template with the server's own formatter call and reporting what its
    count reports (``local_model_server.measure_chat_input``), the thought the prompt ends inside included."""
    from ouroboros import llm_local, local_model, usage_accounting as ua
    from ouroboros.llm import LLMClient
    from ouroboros.local_model_server import input_fingerprint, served_formatter_call
    from ouroboros.local_reply_grammar import gemma4_tail

    queue, sent, usages, counted = list(replies), [], [], []

    class Response:
        def __init__(self, content):  # a reply's text, or the whole message a server returned
            message = content if isinstance(content, dict) else {"role": "assistant", "content": content}
            self.body = {"choices": [{"message": message, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}}

        def model_dump(self):
            return copy.deepcopy(self.body)

    def create(**payload):
        sent.append(copy.deepcopy(payload))
        reply = queue.pop(0)
        return reply if hasattr(reply, "model_dump") else Response(reply)

    manager = SimpleNamespace(serving_context_evidence=lambda **_kwargs: {})
    if template is not None:
        render = served_formatter_call(_vendor_render(template))
        serving = {"context_window": 80000, "confirmed": True, "process_id": 4242}

        def measure(payload, **_kwargs):
            counted.append(copy.deepcopy(payload))
            prompt = render(None, **_as_the_vendor_reads(payload))
            return {**serving, "supported": True, "input_is_exact": True, "input_tokens": 100,
                    "native_input_sha256": input_fingerprint(payload), "output_limit_enforced": True,
                    "reasoning_included_in_limit": True, "gemma4_tail": gemma4_tail(prompt),
                    "think_opened": prompt.rstrip(" \t\r\n").endswith("<think>")}

        manager = SimpleNamespace(serving_context_evidence=lambda **_kwargs: dict(serving),
                                  measure_prepared_input=measure)
    client = LLMClient(api_key="unused")
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    monkeypatch.setattr(llm_local, "local_context_limits", lambda maximum, evidence=None: (0, maximum))
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create))))

    def ask(messages, tools=None, effort="medium", model_role="main", tool_choice="auto"):
        with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="local-gemma4")):
            message, usage = client.chat(messages=copy.deepcopy(messages), model="local", use_local=True,
                                         max_tokens=64, tools=tools, reasoning_effort=effort, model_role=model_role,
                                         tool_choice=tool_choice)
        usages.append(usage)
        return message, sent[-1]

    ask.usages, ask.counted = usages, counted
    return ask


_PIECES = ["a", "b c", "x,y", "}{", "][", ":", "'", '"', "\\", "\n", "\t", "<|", "|>", '<|"', '"|>', "call:",
           "<tool_call|>", "<|tool_call>", "<channel|>", "<|channel>", "</tool_call>", "</think>", "é", "привет", "🌍",
           "0", "-1", "true", "null", "{k:1}", ""]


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
    thought, and the reader reads back the same calls and thought, under ids that name it. Strings may hold quotes,
    newlines, braces, either grammar's markers and delimiter-like text; only the delimiter itself has no spelling."""
    from ouroboros.local_reply_grammar import GEMMA4_CALL_ID, read_gemma4_reply

    render = _vendor_render(GEMMA4_TEMPLATE)
    names = ["read_file", "run_shell", "x_y"]
    hand = [{}, {"path": "/tmp/a b,c}.txt"}, {"q": 'he said "hi", {x: y}'}, {"text": "line1\nline2\ttab \\ back"},
            {"u": "привет 🌍 日本"}, {"s": ""}, {"n": 0, "f": -1.5, "e": 1e-05, "big": 12345678901234567890},
            {"b": True, "c": False, "z": None}, {"list": [1, "two", [3, {"four": 4}], None, True]},
            {"nested": {"inner": {"deep": [{"k": "v"}]}}}, {"marks": "<|channel>thought\nnot mine<channel|>"},
            {"code": "def f(x):\n    return {'a': x}  # <tool_call|> <|tool_call>call:x{}"},
            {"colon": "a:b:c", "brace": "}{", "bracket": "]["}, {"content-type": "text", "key with space": 1}]
    cases = [([("read_file", arguments)], None) for arguments in hand]
    rng = random.Random(20261203)
    for _ in range(400):
        calls = [(rng.choice(names), {f"p{j}": _gemma4_value(rng) for j in range(rng.randint(0, 4))})
                 for _ in range(rng.randint(1, 3))]
        cases.append((calls, rng.choice([None, "I read it first, then compare.", "plan:\n- one\n- two"])))
    for calls, thought in cases:
        reply = _gemma4_turn(render, calls, thought)
        parsed = read_gemma4_reply({"role": "assistant", "content": reply}, [_tool(name) for name in names])
        assert _calls(parsed) == calls, reply
        assert (parsed["content"], parsed.get("reasoning", "")) == (None, thought or ""), reply
        assert [call["id"] for call in parsed["tool_calls"]] == [f"{GEMMA4_CALL_ID}{i}" for i in range(len(calls))]


# llama.cpp b12421 ``tests/test-chat.cpp`` (MIT), the Gemma 4 parser's own vectors, by the line each starts on: the
# reply, its declared tools, and what this lane returns after a user turn (words, reasoning, calls). Where the strict
# reading differs from llama.cpp's, the last field says how: llama.cpp also runs a call after words or inside a thought
# never closed, takes any key, and drops the empty thought and the stray closer after an answer; here those replies
# keep their text verbatim. Its reasoning_format=none case (3149) and the continuation cases (3385 on) are not this
# lane's.
LLAMA_CPP_GEMMA4 = [
    (3132, "Hello, world!", [], ("Hello, world!", "", []), ""),
    (3135, "<|channel>thought\nI'm\nthinking<channel|>Hello, world!\nWhat's up?", [],
     ("Hello, world!\nWhat's up?", "I'm\nthinking", []), ""),
    (3142, "<|channel>thought<channel|>Hello, world!\nWhat's up?", [], ("Hello, world!\nWhat's up?", "", []), ""),
    (3156, f"<|tool_call>call:get_time{{city:{Q}London{Q}}}<tool_call|>", ["get_time"],
     ("", "", [("get_time", {"city": "London"})]), ""),
    (3164, f"<|tool_call>call:get_time{{city:{Q}San Francisco{Q}}}<tool_call|>", ["get_time"],
     ("", "", [("get_time", {"city": "San Francisco"})]), ""),
    (3171, "<|tool_call>call:empty_args{}<tool_call|>", ["empty_args"], ("", "", [("empty_args", {})]), ""),
    (3178, f"Hello, world!\nWhat's up?<|tool_call>call:get_time{{city:{Q}Paris{Q}}}<tool_call|>", ["get_time"],
     (f"Hello, world!\nWhat's up?<|tool_call>call:get_time{{city:{Q}Paris{Q}}}<tool_call|>", "", []),
     "llama.cpp: words, then the call"),
    (3185, f"<|tool_call>call:get_time{{city:{Q}Paris{Q}}}<tool_call|>", ["get_time"],
     ("", "", [("get_time", {"city": "Paris"})]), ""),
    (3193, f"<|channel>thought\nI'm\nthinking<channel|><|tool_call>call:get_time{{city:{Q}Paris{Q}}}<tool_call|>",
     ["get_time"], ("", "I'm\nthinking", [("get_time", {"city": "Paris"})]), ""),
    (3205, f"<|channel>thought\nI'm\nthinking<|tool_call>call:get_time{{city:{Q}Paris{Q}}}<tool_call|>", ["get_time"],
     ("", f"I'm\nthinking<|tool_call>call:get_time{{city:{Q}Paris{Q}}}<tool_call|>", []),
     "llama.cpp: the thought ends at the call, which runs"),
    (3216, f"<|tool_call>call:get_time{{city:{Q}London{Q}}}<tool_call|>"
           f"<|tool_call>call:get_weather{{city:{Q}Paris{Q}}}<tool_call|>", ["get_time", "get_weather"],
     ("", "", [("get_time", {"city": "London"}), ("get_weather", {"city": "Paris"})]), ""),
    (3228, "<|tool_call>call:special_function{arg1:42}<tool_call|>", ["special_function"],
     ("", "", [("special_function", {"arg1": 42})]), ""),
    (3235, "<|tool_call>call:special_function{arg1:-7}<tool_call|>", ["special_function"],
     ("", "", [("special_function", {"arg1": -7})]), ""),
    (3242, "<|tool_call>call:amount{orig:3.14}<tool_call|>", ["amount"], ("", "", [("amount", {"orig": 3.14})]), ""),
    (3249, "<|tool_call>call:toggle{enabled:true}<tool_call|>", ["toggle"],
     ("", "", [("toggle", {"enabled": True})]), ""),
    (3256, "<|tool_call>call:toggle{enabled:false}<tool_call|>", ["toggle"],
     ("", "", [("toggle", {"enabled": False})]), ""),
    (3263, "<|tool_call>call:set_nullable{value:null}<tool_call|>", ["set_nullable"],
     ("", "", [("set_nullable", {"value": None})]), ""),
    (3270, f"<|tool_call>call:todo_list{{todos:[{Q}buy milk{Q},{Q}walk dog{Q}]}}<tool_call|>", ["todo_list"],
     ("", "", [("todo_list", {"todos": ["buy milk", "walk dog"]})]), ""),
    (3277, f"<|tool_call>call:set_config{{config:{{theme:{Q}dark{Q},count:3}}}}<tool_call|>", ["set_config"],
     ("", "", [("set_config", {"config": {"theme": "dark", "count": 3}})]), ""),
    (3284, "<|tool_call>call:todo_list{todos:[]}<tool_call|>", ["todo_list"],
     ("", "", [("todo_list", {"todos": []})]), ""),
    (3291, "<|tool_call>call:set_config{config:{}}<tool_call|>", ["set_config"],
     ("", "", [("set_config", {"config": {}})]), ""),
    (3298, "<|tool_call>call:amount{orig:1.5e10}<tool_call|>", ["amount"],
     ("", "", [("amount", {"orig": 1.5e10})]), ""),
    (3340, f"<|tool_call>call:shape{{edits:[{{newText:{Q}b{Q},oldText:{Q}a{Q}}}],path:{Q}f.c{Q}}}<tool_call|>",
     ["shape"], ("", "", [("shape", {"edits": [{"newText": "b", "oldText": "a"}], "path": "f.c"})]), ""),
    (3347, f"<|tool_call>call:shape{{count:3,edits:[],headers:{{{Q}accept:lang{Q}:{Q}en{Q},'content-type':{Q}text{Q}}},"
           f"mode:{Q}fast{Q},options:{{b:1,a:[true]}},path:{Q}f{Q}}}<tool_call|>", ["shape"],
     (f"<|tool_call>call:shape{{count:3,edits:[],headers:{{{Q}accept:lang{Q}:{Q}en{Q},'content-type':{Q}text{Q}}},"
      f"mode:{Q}fast{Q},options:{{b:1,a:[true]}},path:{Q}f{Q}}}<tool_call|>", "", []),
     "llama.cpp: the call, with a key its template prints back as two"),
    (3353, f"<|tool_call>call:shape{{edits:[],headers:{{\"content-type\":{Q}text{Q}}},path:{Q}f{Q}}}<tool_call|>",
     ["shape"], ("", "", [("shape", {"edits": [], "headers": {"content-type": "text"}, "path": "f"})]), ""),
    (3360, "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<channel|>", [],
     ("Hello, world!\nWhat's up?<channel|>", "", []), "llama.cpp: drops the stray closer"),
    (3366, "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<|channel>thought\n<channel|>", [],
     ("Hello, world!\nWhat's up?<|channel>thought\n<channel|>", "", []), "llama.cpp: drops the empty thought"),
    (3372, "<|channel>thought\n<channel|>Hello, world!\nWhat's up?<|channel>thought\n<channel|><channel|>", [],
     ("Hello, world!\nWhat's up?<|channel>thought\n<channel|><channel|>", "", []), "llama.cpp: drops both"),
    (3378, "<|channel><|channel>thought\n<channel|>Hello, world!\nWhat's up?", [],
     ("Hello, world!\nWhat's up?", "", []), ""),
]


@pytest.mark.parametrize("line,reply,declared,expected,departure", LLAMA_CPP_GEMMA4,
                         ids=[f"test-chat.cpp:{vector[0]}" for vector in LLAMA_CPP_GEMMA4])
def test_the_built_in_lane_reads_llama_cpps_gemma4_vectors_strictly(tmp_path, monkeypatch, line, reply, declared,
                                                                    expected, departure):
    """Each vector through the lane as Main's own work at effort medium, after a user turn."""
    ask = _local_lane(tmp_path, monkeypatch, [reply])
    message, _payload = ask([{"role": "user", "content": "go"}], [_tool(name) for name in declared] or None)
    assert _shown(message) == expected
    if message.get("tool_calls"):  # nothing of the reply's markup goes back: its template renders the calls
        assert message["content"] is None


# Shapes only a prompt left open can make: after a tool response with reasoning on, the Unsloth template ends the prompt
# with "<|channel>thought\n" (:386-388), so the reply starts inside the thought; llama.cpp's own copy of Google's
# template ends the same prompt with "<tool_response|>" (:340) and opens nothing. Each reply, then what it reads as
# after that prompt from each template.
AFTER_A_TOOL_RESPONSE = [
    ("It is 15:27.<channel|>", ("", "It is 15:27.", []), ("It is 15:27.<channel|>", "", [])),
    ("I will check again.<channel|>" + GCALL, ("", "I will check again.", [("get_time", {})]),
     ("I will check again.<channel|>" + GCALL, "", [])),
    ("Checked.<channel|>It is 15:27.", ("It is 15:27.", "Checked.", []), ("Checked.<channel|>It is 15:27.", "", [])),
    ("<channel|>It is 15:27.", ("It is 15:27.", "", []), ("<channel|>It is 15:27.", "", [])),
    ("Still thinking about it", ("", "Still thinking about it", []), ("Still thinking about it", "", [])),
    ("Checking.<|tool_call>call:get_time{}<tool_call|>", ("", "Checking.<|tool_call>call:get_time{}<tool_call|>", []),
     ("Checking.<|tool_call>call:get_time{}<tool_call|>", "", [])),
    (GCALL, ("", GCALL, []), ("", "", [("get_time", {})])),
    ("<|channel>thought\nAgain.<channel|>" + GCALL, ("", "<|channel>thought\nAgain.", [("get_time", {})]),
     ("", "Again.", [("get_time", {})])),
]
_AFTER_A_TOOL_RESULT = [{"role": "user", "content": "What time is it?"}, {"role": "assistant", "content": "",
    "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c0", "content": "15:27"}]


@pytest.mark.parametrize("reply,unsloth,google", AFTER_A_TOOL_RESPONSE)
def test_after_a_tool_response_a_reply_is_read_from_where_its_prompt_left_the_model(tmp_path, monkeypatch, reply,
                                                                                   unsloth, google):
    """The lane reads a reply from where the rendered prompt left the model, as the owned server's count saw it, never
    from the last row's role or the switch: both templates get the same request (review gtc-r2, Astra #6)."""
    for template, expected in ((GEMMA4_TEMPLATE, unsloth), (GOOGLE_GEMMA4_TEMPLATE, google)):
        ask = _local_lane(tmp_path, monkeypatch, [reply], template=template)
        message, payload = ask(_AFTER_A_TOOL_RESULT, [_tool("get_time")])
        assert payload["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
        assert _shown(message) == expected, template.name


_WITH_WORDS = [{**row, "content": "Let me check."} if row["role"] == "assistant" else row for row in _AFTER_A_TOOL_RESULT]
_GEMMA4_PROMPTS = {  # each situation's messages, and how each of the two Gemma 4 copies ends it, reasoning on / off
    "user-turn": ([{"role": "user", "content": "What time is it?"}],
                  {"unsloth": ("<|turn>model\n", "<|turn>model\n<|channel>thought\n<channel|>"),
                   "google": ("<|turn>model\n", "<|turn>model\n<|channel>thought\n<channel|>")}),
    "after-a-tool-response": (_AFTER_A_TOOL_RESULT,
                              {"unsloth": ("<tool_response|><|channel>thought\n", "<tool_response|>"),
                               "google": ("<tool_response|>", "<tool_response|>")}),
    "after-a-tool-response-and-words": (_WITH_WORDS, {"unsloth": ("<turn|>\n<|channel>thought\n", "<turn|>\n"),
                                                      "google": ("<turn|>\n", "<turn|>\n")}),
}


def _counted(monkeypatch, template, messages, switch):
    """``measure_chat_input``'s result for ``messages`` rendered by ``template``, through the owned server's own count
    code with a stand-in vendor module (the formatter is the real template behind the server's own formatter call)."""
    import types

    from ouroboros.local_model_server import measure_chat_input, served_formatter_call

    def handler_from(chat_formatter):
        def handler(**kwargs):
            return chat_formatter(**kwargs)
        return handler

    chat_format = types.ModuleType("llama_cpp.llama_chat_format")
    chat_format.chat_formatter_to_chat_completion_handler = handler_from
    package = types.ModuleType("llama_cpp")
    package.__version__, package.llama_chat_format = "0.3.38", chat_format
    monkeypatch.setitem(sys.modules, "llama_cpp", package)
    monkeypatch.setitem(sys.modules, "llama_cpp.llama_chat_format", chat_format)
    render = served_formatter_call(_vendor_render(template))

    def formatter(**kwargs):
        return SimpleNamespace(prompt=render(None, **{key: value for key, value in kwargs.items() if value is not None},
                                             enable_thinking=switch), added_special=True)

    model = SimpleNamespace(chat_handler=handler_from(formatter), chat_format="", _chat_handlers={},
                            n_ctx=lambda: 80000, tokenize=lambda text, **_kwargs: list(range(len(text) // 4)))
    return measure_chat_input(model, {"messages": copy.deepcopy(messages), "tools": [_tool("get_time")]})


@pytest.mark.parametrize("situation", sorted(_GEMMA4_PROMPTS))
def test_the_count_says_how_a_prompt_ended_only_by_gemma4s_own_tails(monkeypatch, situation):
    """The owned server's count (``measure_chat_input``) reports, from the very render generation uses, which of Gemma
    4's own generation-prompt tails the prompt ended with: both Gemma 4 copies in every situation, reasoning on and
    off; every other template's prompt, the shipped Qwen presets' and the two others included, reports none. The
    prompt's text stays out of the result."""
    messages, tails = _GEMMA4_PROMPTS[situation]
    for copy_name, template in (("unsloth", GEMMA4_TEMPLATE), ("google", GOOGLE_GEMMA4_TEMPLATE)):
        for switch, expected in zip((True, False), tails[copy_name]):
            result = _counted(monkeypatch, template, messages, switch)
            assert result["supported"] and result["gemma4_tail"] == expected, (copy_name, switch)
            assert "What time is it?" not in json.dumps(result)
    others = [*QWEN_TEMPLATES.values(), FIXTURES / "llama-cpp-qwen2.5-7b-instruct-chat-template.jinja",
              FIXTURES / "llama-cpp-llama-3.1-8b-instruct-chat-template.jinja"]
    for template in others:
        for switch in (True, False):
            assert _counted(monkeypatch, template, messages, switch)["gemma4_tail"] == "", (template.name, switch)


GEMMA4_STAYS_TEXT = [
    "<|tool_call>call:get_time{}<tool_call|> Done.",  # words after the calls
    "<|tool_call>call:get_time{}<tool_call|> and <|tool_call>call:get_time{}<tool_call|>",  # words between calls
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
    GCALL + "\n" + QCALL,  # a mixed batch (review gtc-r2, Astra #2)
    # Keys the template would print back as other keys (Astra #4): structure, a delimiter, an edge space, a quote.
    f"<|tool_call>call:get_time{{{Q}x:1,y{Q}:2}}<tool_call|>",
    f"<|tool_call>call:get_time{{headers:{{{Q}accept:lang{Q}:{Q}en{Q}}}}}<tool_call|>",
    f"<|tool_call>call:get_time{{{Q}a,b{Q}:1}}<tool_call|>",
    f"<|tool_call>call:get_time{{{Q}[a]{Q}:1}}<tool_call|>",
    f"<|tool_call>call:get_time{{{Q}a{{b}}{Q}:1}}<tool_call|>",
    f"<|tool_call>call:get_time{{{Q} a{Q}:1}}<tool_call|>",
    "<|tool_call>call:get_time{'\"a\"':1}<tool_call|>",
    f"<|tool_call>call:get_time{{{Q}{Q}:1}}<tool_call|>",
    f"<|tool_call>call:get_time{{a{Q}b:1}}<tool_call|>",
]


@pytest.mark.parametrize("reply", GEMMA4_STAYS_TEXT)
def test_a_gemma4_reply_that_is_not_only_whole_declared_calls_is_its_text_verbatim(tmp_path, monkeypatch, reply):
    ask = _local_lane(tmp_path, monkeypatch, [reply])
    message, _payload = ask([{"role": "user", "content": "go"}], [_tool("get_time")])
    assert _shown(message) == (reply, "", [])


def test_a_gemma4_reply_is_read_strictly_in_its_templates_order():
    """Thought then calls: the calls; thought then words: the words; words then a call: the text, which the Gemma 4
    reader leaves to the reader every other reply goes to; an undeclared tool: the text, verbatim."""
    thought = "<|channel>thought\nI need the time.<channel|>"
    assert _read(thought + GCALL) == ("", "I need the time.", [("get_time", {})])
    assert _read(thought + "\n\n" + GCALL + "\n" + GCALL + "\n") == ("", "I need the time.", [("get_time", {})] * 2)
    assert _read(thought + "It is noon.") == ("It is noon.", "I need the time.", [])
    assert _read(thought + "Let me check." + GCALL) == ("Let me check." + GCALL, "I need the time.", [])
    assert _read(thought + "<|channel>thought\nAnd the date.<channel|>" + GCALL) == (
        "", "I need the time.\n\nAnd the date.", [("get_time", {})])
    assert _read("<|channel>thought\nStill planning") == ("", "Still planning", [])
    assert _read("Let me check." + GCALL) is None and _read("  \n" + GCALL) == ("", "", [("get_time", {})])
    assert _read(thought + GCALL, declared=()) == (GCALL, "I need the time.", [])
    assert _read(GCALL + "<channel|>") == (GCALL + "<channel|>", "", [])  # nothing but whitespace after the calls
    assert _read(GCALL + "<|channel>thought\n<channel|>") == (GCALL + "<|channel>thought\n<channel|>", "", [])
    assert _read(GCALL, tool_choice="none") == (GCALL, "", [])
    assert _read("<channel|>" + GCALL) is None  # a closer opens nothing: not this grammar's first marker


@pytest.mark.parametrize("reply", [
    "> Example: " + GCALL,
    "Example from the manual:\n\n    " + GCALL,
    "```\n" + GCALL + "\n```",
    "<|channel>thought\nThe manual says:\n```\n" + GCALL + "\n```\n<channel|>```\n" + GCALL + "\n```",
    "<|channel>thought\nAn example: <channel|>> " + GCALL,
], ids=["blockquote", "indented-code", "fence", "thought-then-fence", "thought-then-blockquote"])
def test_a_markdown_example_of_a_call_is_text(tmp_path, monkeypatch, reply):
    """Review gtc-r2, Astra #1: a call shown in Markdown never runs."""
    ask = _local_lane(tmp_path, monkeypatch, [reply])
    message, _payload = ask([{"role": "user", "content": "Show the notation."}], [_tool("get_time")])
    assert _calls(message) == [] and reply.endswith(message["content"])


def test_a_refused_call_keeps_its_whole_text_with_no_reasoning_read_out_of_it(tmp_path, monkeypatch):
    """Review gtc-r2, Astra #5: a refused Gemma 4 call is the reply's text whole; no other grammar reads it again."""
    raw = f"<|tool_call>call:note{{text:{Q}line one\n</think>\nline two{Q}}}<tool_call|>"
    ask = _local_lane(tmp_path, monkeypatch, [raw, raw])
    refused, _payload = ask([{"role": "user", "content": "Note it."}], [_tool("get_time")])
    assert (refused["content"], refused.get("reasoning_content"), _calls(refused)) == (raw, None, [])
    called, _payload = ask([{"role": "user", "content": "Note it."}], [_tool("note")])
    assert _calls(called) == [("note", {"text": "line one\n</think>\nline two"})]


@pytest.mark.parametrize("call", [GCALL, QCALL], ids=["gemma4", "qwen"])
def test_a_request_that_forbids_tools_gets_a_call_written_in_its_text_as_text(tmp_path, monkeypatch, call):
    """``tool_choice`` none, as llama.cpp reads it (b12421 gemma4.cpp:354), in either grammar (#4806): the reply is the
    text the model wrote; with tools allowed the same reply is a call."""
    ask = _local_lane(tmp_path, monkeypatch, [call, call])
    for choice, expected in (("none", (call, "", [])), ("auto", ("", "", [("get_time", {})]))):
        message, payload = ask([{"role": "user", "content": "Give the notation."}], [_tool("get_time")],
                               tool_choice=choice)
        assert (payload["tool_choice"], _shown(message)) == (choice, expected)


def test_the_4806_reply_is_a_call_when_tools_are_allowed_and_an_answer_when_they_are_forbidden(tmp_path, monkeypatch):
    """#4806's own reply: at ``none`` it is read as the same reply is read in a request with no tools at all, an
    answer whose leading reasoning goes beside it, and the call stays its text; at ``auto`` too now, since its call line
    is indented four spaces after the thought's closing line, a Markdown code example (review nv-r13; it ran as a call
    before). The same reply without the indentation, behind a Qwen preset's own count (with none its first marker
    would be Gemma 4's), is a call where tools are allowed, and the same answer as with no tools where they are
    forbidden (review nv-r16, Neon). A real ``tool_calls`` field the server returns is the server's and stays,
    whatever the choice."""
    reply, plain = _INDENTED_EXAMPLES[0], "<|channel> Gemma\n</think>\n" + QCALL
    native = {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_server_0", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}]}
    rows, tools = [{"role": "user", "content": "Show the notation."}], [_tool("get_time")]
    ask = _local_lane(tmp_path, monkeypatch, [plain, plain, plain], template=QWEN_TEMPLATES["qwen35-9b"])
    called, _payload = ask(rows, tools)
    kept, payload = ask(rows, tools, tool_choice="none")
    answer, _payload = ask(rows)
    assert _shown(called) == ("", "<|channel> Gemma", [("get_time", {})])
    assert payload["tool_choice"] == "none" and _shown(kept) == (QCALL, "<|channel> Gemma", []) == _shown(answer)
    ask = _local_lane(tmp_path, monkeypatch, [reply, reply, reply, native, native])
    allowed, _payload = ask(rows, tools)
    forbidden, payload = ask(rows, tools, tool_choice="none")
    answer, _payload = ask(rows)
    assert _shown(allowed) == (QCALL, "<|channel> Gemma", []) == _shown(answer)
    assert payload["tool_choice"] == "none" and _shown(forbidden) == _shown(answer)
    assert _calls(forbidden) == [] and forbidden["content"] == reply[reply.index(QCALL):]
    for choice in ("none", "auto"):
        message, _payload = ask(rows, tools, tool_choice=choice)
        assert [call["id"] for call in message["tool_calls"]] == ["call_server_0"] and _calls(message) == [
            ("get_time", {})]


@pytest.mark.parametrize("reply", [
    "<channel|> " * 32000,  # a looping small model's stray closers
    "<|channel>thought x<channel|>" * 32000 + "Answer",
    "<|channel>thought x<channel|>" * 32000 + GCALL,
    "<|channel>thought\n<channel|>" * 32000 + "x",
    "<|channel>thought" + " " * 300000 + "x",
    "<|tool_call>call: x " * 20000 + GCALL,
    GCALL * 20000,
    GCALL + "<channel|>" * 32000,
    "<|tool_call>call:get_time{a:" + "[" * 5000 + "]" * 5000 + "}<tool_call|>",  # past the recursion limit: text
    "<|tool_call>call:get_time{" + f"{Q}k{Q}:1," * 20000 + "z:1}<tool_call|>",
    "<|channel>" * 32000 + GCALL,  # bare openers before no thought
    "<|channel><|channel>thought x<channel|>" * 16000 + GCALL,  # a bare opener before each thought
], ids=["stray-closers", "thoughts", "thoughts-then-call", "empty-thoughts", "open-thought-then-spaces",
        "named-calls", "calls", "call-then-closers", "deep-array", "quoted-keys", "bare-openers",
        "bare-opener-before-each-thought"])
def test_gemma4_replies_are_read_in_linear_time(reply):
    """The reader peels thoughts, finds markers and parses values by index, never by repeated slicing, searching or
    backtracking, so a looping small model's output costs one pass. The budget is this process's CPU time."""
    import time

    from ouroboros.local_reply_grammar import read_gemma4_reply

    for tail in (None, "<|turn>model\n", "<tool_response|><|channel>thought\n"):
        began = time.process_time()
        read_gemma4_reply({"content": reply}, [_tool("get_time")], tail=tail)
        assert time.process_time() - began < 0.5


def test_a_gemma4_call_goes_back_as_the_model_wrote_it_and_the_next_round_continues(tmp_path, monkeypatch):
    """The return path through the lane and the owned server's formatter call: the template gets the reader's call as
    an object, so the next prompt holds the call byte for byte as generated (keys sorted, strings in the delimiter)
    where the JSON text would read ``call:read_file{"limit": 20, …}``; with nothing added after a result, the next
    round's prompt continues the last one exactly."""
    from ouroboros.local_model_server import served_formatter_call

    template = served_formatter_call(_vendor_render(GEMMA4_TEMPLATE))
    first = f"<|tool_call>call:read_file{{limit:20,path:{Q}/tmp/a b,c}}.txt{Q}}}<tool_call|>"
    second = f"<|tool_call>call:read_file{{path:{Q}заметки/a.md{Q}}}<tool_call|>"
    ask = _local_lane(tmp_path, monkeypatch, [first, second, "Both are read."])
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


def test_with_reasoning_on_the_thought_the_template_opens_is_read_and_each_call_goes_back_whole(tmp_path, monkeypatch):
    """Effort medium asks Gemma 4's template to reason: it opens the system turn with ``<|think|>`` and, after a tool
    response, ends the prompt inside a thought the reply then closes (the count reports it). That thought is the
    call's reasoning, and the call itself goes back as written."""
    from ouroboros.local_model_server import served_formatter_call

    template = served_formatter_call(_vendor_render(GEMMA4_TEMPLATE))
    first = f"<|tool_call>call:read_file{{path:{Q}a.md{Q}}}<tool_call|>"
    second = f"<|tool_call>call:read_file{{path:{Q}b.md{Q}}}<tool_call|>"
    ask = _local_lane(tmp_path, monkeypatch, [f"<|channel>thought\nFirst a.md.<channel|>{first}",
                                              f"Now b.md.<channel|>{second}", "Both are read."],
                      template=GEMMA4_TEMPLATE)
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
    assert [_shown(message) for message in replies[:2]] == [
        ("", "First a.md.", [("read_file", {"path": "a.md"})]), ("", "Now b.md.", [("read_file", {"path": "b.md"})])]
    assert first in prompts[1] and second in prompts[2]


def test_in_the_loops_shape_the_next_prompt_continues_the_last_and_the_call_follows_as_written(tmp_path, monkeypatch):
    """Every loop round ends in a user row (the round's facts), so the template opens no thought and renders no past
    one: with Main reasoning, the next prompt starts with the last, then the call exactly as the model wrote it; only
    the thought before it is evaluated again."""
    from ouroboros.local_model_server import served_formatter_call

    template = served_formatter_call(_vendor_render(GEMMA4_TEMPLATE))
    call = f"<|tool_call>call:read_file{{path:{Q}a.md{Q}}}<tool_call|>"
    ask = _local_lane(tmp_path, monkeypatch, [f"<|channel>thought\nRead a.md first.<channel|>{call}", "Done."],
                      template=GEMMA4_TEMPLATE)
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


def test_a_gemma4_calls_replayed_arguments_print_as_their_json_and_name_their_own_keys(tmp_path):
    """Review gtc-r2, Astra #7 and Opus N5: a template that interpolates a reader's call's arguments prints the JSON the
    wire carried; one that reads ``arguments.text`` gets the argument named text, or its default, never that JSON.
    Only the Gemma 4 reader's calls are objects: any other call keeps the text the target hands the template."""
    from ouroboros.local_model_server import served_formatter_call

    path = tmp_path / "template.jinja"
    path.write_text("{% for m in messages %}{% for c in m.tool_calls or [] %}"
                    "{{ c.function.arguments.text|default('missing') }}|{{ c.function.arguments }};"
                    "{% endfor %}{% endfor %}", encoding="utf-8")
    with_text, without = json.dumps({"text": "hello", "count": 2}), json.dumps({"count": 2})
    rows = [{"role": "user", "content": "U"}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": "note", "arguments": arguments}}
        for call_id, arguments in (("call_gemma4_0", with_text), ("call_gemma4_1", without),
                                   ("call_local_0", with_text))]}]
    rendered = served_formatter_call(_vendor_render(path))(None, messages=rows)
    assert rendered == f"hello|{with_text};missing|{without};missing|{with_text};"


@pytest.mark.parametrize("call_id", ["call_local_0", "call_gemma4_0", "c0"])
def test_a_template_that_prints_the_arguments_prints_what_the_target_printed(tmp_path, call_id):
    """Review qr-r1, Astra: a template that prints a call's arguments as text keeps the target's bytes, interpolated
    (``{{ arguments }}``, ``|string``, ``~``) or ``|tojson``-encoded (a JSON string, ``"{\\"path\\": …}"``); only the
    Gemma 4 reader's own calls reach it as objects, as on the target, and ``|tojson`` encodes those as the object."""
    from ouroboros.local_model_server import served_formatter_call

    arguments = json.dumps({"path": "заметки/a.md", "flag": True, "none": None})
    rows = [{"role": "user", "content": "U"}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": "note", "arguments": arguments}}]}]
    for body, text, objects in (
            ("{{ a }}|{{ a|string }}|{{ '' ~ a }}", f"{arguments}|{arguments}|{arguments}", None),
            ("{{ a|tojson }}", json.dumps(arguments, ensure_ascii=False), json.dumps(json.loads(arguments),
                                                                                   ensure_ascii=False))):
        path = tmp_path / "template.jinja"
        path.write_text("{% for m in messages %}{% for c in m.tool_calls or [] %}{% set a = c.function.arguments %}"
                        + body + "{% endfor %}{% endfor %}", encoding="utf-8")
        render = _vendor_render(path)
        if call_id != "call_gemma4_0":
            assert _the_targets_formatter_call(render)(None, messages=rows) == text
        expected = (objects or text) if call_id == "call_gemma4_0" else text
        assert served_formatter_call(render)(None, messages=rows) == expected


def _object_rows(messages):
    """``messages`` with every call's JSON-object arguments as plain objects."""
    return [{**message, "tool_calls": [{**call, "function": {**call["function"], "arguments": json.loads(
        call["function"]["arguments"])}} for call in message["tool_calls"]]} if message.get("tool_calls")
        else message for message in messages]


def _the_targets_formatter_call(render):
    """The target's ``local_model_server.served_formatter_call`` for a call no Gemma 4 reader read (origin/ouroboros
    3f6eb1e03 for every call), written out: the messages as given, and every call's JSON-object arguments as objects
    only if the template fails on them."""
    def call(self, *, messages, **kwargs):
        try:
            return render(self, messages=messages, **kwargs)
        except Exception:
            return render(self, messages=_object_rows(messages), **kwargs)

    return call


# The shipped presets whose templates print a call handed its arguments as text with no parameters at all (#4775).
_DROPPED_ON_TEXT = ("qwen35-9b", "qwen36-35b-a3b")


@pytest.mark.parametrize("name", sorted(QWEN_TEMPLATES))
def test_a_qwen_call_goes_back_with_its_parameters_and_the_next_prompt_continues_the_last(tmp_path, monkeypatch, name):
    """#4775. The reference preset ``qwen35-9b`` and ``qwen36-35b-a3b`` print a call whose arguments are text without
    a single ``<parameter>``: from the second round on the model read its own call as ``read_file()``. Handed the
    object, every shipped preset's template and the stand's render the call byte for byte as the model wrote it, so the
    next prompt is the last one and the generation; ``qwen38-27b`` and the stand's, which refused the text and got the
    object on the retry, render exactly what the target rendered."""
    from ouroboros.local_model_server import served_formatter_call

    render = _vendor_render(QWEN_TEMPLATES[name])
    template = served_formatter_call(render)
    written = ("<tool_call>\n<function=read_file>\n<parameter=path>\n/x\n</parameter>\n<parameter=limit>\n3\n"
               "</parameter>\n</function>\n</tool_call>")
    tools = [_tool("read_file", {"path": {"type": "string"}, "limit": {"type": "integer"}})]
    ask = _local_lane(tmp_path, monkeypatch, [written, "Read."], template=QWEN_TEMPLATES[name])
    rows = [{"role": "user", "content": "Read /x."}]
    message, payload = ask(rows, tools, effort="none")
    first = template(None, **_as_the_vendor_reads(payload))
    assert _calls(message) == [("read_file", {"path": "/x", "limit": 3})]
    rows += [message, {"role": "tool", "tool_call_id": message["tool_calls"][0]["id"], "content": "ok"}]
    _message, payload = ask(rows, tools, effort="none")
    vendor = _as_the_vendor_reads(payload)
    second = template(None, **vendor)
    assert second.startswith(first + written)
    target = _the_targets_formatter_call(render)(None, **vendor)
    assert (target == second) is (name not in _DROPPED_ON_TEXT)
    if name in _DROPPED_ON_TEXT:
        assert "<function=read_file>\n</function>" in target  # what the target hands these presets' model


# Review qr-r3, Astra section 2: a template that guards a call with Jinja's ordinary truth test and prints parameters
# only from a mapping. Its control render drops the text's value and shows the object's, so every call goes as an
# object; an empty one is false, and the whole call would vanish.
_GUARDED = """{%- for m in messages -%}
{%- if m.role == 'user' -%}{{ '[user]' + m.content }}
{%- elif m.role == 'assistant' -%}
{%- for call in m.tool_calls or [] -%}
{%- set args = call.function.arguments -%}
{%- if args -%}
{{- '<tool_call>\\n<function=' + call.function.name + '>\\n' -}}
{%- if args is mapping -%}
{%- for key, value in args.items() -%}
{{- '<parameter=' + key + '>\\n' + value|string + '\\n</parameter>\\n' -}}
{%- endfor -%}
{%- endif -%}
{{- '</function>\\n</tool_call>' -}}
{%- endif -%}
{%- endfor -%}
{%- elif m.role == 'tool' -%}{{ '[result]' + m.content }}
{%- endif -%}
{%- endfor -%}"""


@pytest.mark.parametrize("name", ["guarded", *_DROPPED_ON_TEXT])
def test_a_call_without_arguments_goes_back_as_text_on_a_switched_template(tmp_path, monkeypatch, name):
    """``memory_map()`` and ``codebase_health()`` are real tools without parameters. On a template whose control
    switched it to objects, such a call keeps its ``"{}"``: the guarded template still names each one (two different
    histories stay two requests) and a mixed turn shows both calls and the parameter; the reference presets render it
    exactly as the target does, and a call with arguments still with them."""
    from ouroboros.local_model_server import served_formatter_call

    path = QWEN_TEMPLATES.get(name) or tmp_path / "guarded.jinja"
    if name == "guarded":
        path.write_text(_GUARDED, encoding="utf-8")
    render = _vendor_render(path)
    xml = {"memory_map": "<tool_call>\n<function=memory_map>\n</function>\n</tool_call>",
           "codebase_health": "<tool_call>\n<function=codebase_health>\n</function>\n</tool_call>",
           "read_file": "<tool_call>\n<function=read_file>\n<parameter=path>\n/x\n</parameter>\n</function>\n</tool_call>"}
    tools = [_tool("memory_map"), _tool("codebase_health"), _tool("read_file", {"path": {"type": "string"}})]
    start = [{"role": "user", "content": "Inspect."}]
    served, target = {}, {}
    for turn in (["memory_map"], ["codebase_health"], ["memory_map", "read_file"]):
        ask = _local_lane(tmp_path, monkeypatch, ["\n".join(xml[call] for call in turn), "Done."], template=path)
        message, _payload = ask(start, tools, effort="none")
        assert [call for call, _arguments in _calls(message)] == turn
        results = [{"role": "tool", "tool_call_id": call["id"], "content": "OK"} for call in message["tool_calls"]]
        _message, payload = ask([*start, message, *results], tools, effort="none")
        vendor = _as_the_vendor_reads(payload)
        served[turn[0] if len(turn) == 1 else "mixed"] = served_formatter_call(render)(None, **vendor)
        target[turn[0] if len(turn) == 1 else "mixed"] = _the_targets_formatter_call(render)(None, **vendor)
    for call in ("memory_map", "codebase_health"):
        assert "<function=" + call + ">" in served[call]
        assert (served[call] == target[call]) if name != "guarded" else (xml[call] in served[call])
    assert served["memory_map"] != served["codebase_health"]
    assert "<function=memory_map>" in served["mixed"] and "<parameter=path>\n/x\n</parameter>" in served["mixed"]


_READ_FILE_XML = "<tool_call>\n<function=read_file>\n<parameter=path>\n/x\n</parameter>\n</function>\n</tool_call>"
_READ_FILE_JSON = '<tool_call>\n{"name": "read_file", "arguments": {"path": "/x", "limit": 3}}\n</tool_call>'
_N1 = "The test expects <|tool_call>call:get_time{}<tool_call|> to be read as a call; I'll open the file."
# Each reply and what the target's lane returns for it (origin/ouroboros 3f6eb1e03, ``llm_local._chat_local``):
# content, the reasoning beside calls, the reasoning beside an answer, the calls.
QWEN_CORPUS = [
    ("Hello. I am Ouroboros.", ("Hello. I am Ouroboros.", None, None, [])),
    ("I am greeting my human.\n</think>\n\nHello.", ("Hello.", None, "I am greeting my human.", [])),
    ("<think>\nA greeting.\n</think>\n\nHello.", ("Hello.", None, "A greeting.", [])),
    ("\n</think>\n\nHi again.", ("Hi again.", None, None, [])),
    ("Gemma closes a thought with <channel|> after its reasoning.\n</think>\n\nThe closer is `<channel|>`.",
     ("The closer is `<channel|>`.", None, "Gemma closes a thought with <channel|> after its reasoning.", [])),
    ("Gemma 4 ends a thought with `<channel|>`; that is all.",
     ("Gemma 4 ends a thought with `<channel|>`; that is all.", None, None, [])),
    ("Read it.\n</think>\n" + _READ_FILE_XML, (None, "Read it.", None, [("read_file", {"path": "/x"})])),
    # Only a whole call, from its first character to its end: a call even where the template opened a thought the
    # reply never closes (reasoning on: medium), as on the target (review nv-r16, Neon). Words before one keep it text.
    (_READ_FILE_JSON, (None, None, None, [("read_file", {"path": "/x", "limit": 3})])),
    ("Both.\n</think>\n\n" + _READ_FILE_XML + "\n" + _READ_FILE_JSON,
     (None, "Both.", None, [("read_file", {"path": "/x"}), ("read_file", {"path": "/x", "limit": 3})])),
    ("Let me check.\n" + _READ_FILE_XML, {"none": ("Let me check.", None, None, [("read_file", {"path": "/x"})]),
                                          "medium": ("Let me check.\n" + _READ_FILE_XML, None, None, [])}),
    # Review gtc-r2, Opus N1 and Fable N1: a thought the template opened quotes a whole Gemma 4 call, then a real call.
    (_N1 + "\n</think>\n\n" + _READ_FILE_XML, (None, _N1, None, [("read_file", {"path": "/x"})])),
    ("The test expects `<|tool_call>call:get_time{}<tool_call|>` to be read as a call.\n</think>\n\n" + _READ_FILE_XML,
     (None, "The test expects `<|tool_call>call:get_time{}<tool_call|>` to be read as a call.", None,
      [("read_file", {"path": "/x"})])),
    ("The failing vector is <|tool_call>call:get_time{}<tool_call|>; I should read the test.\n</think>\n\n"
     + _READ_FILE_XML, (None, "The failing vector is <|tool_call>call:get_time{}<tool_call|>; I should read the test.",
                        None, [("read_file", {"path": "/x"})])),
    ("Not `<|tool_call>call:get_time{}<tool_call|>` but:\n" + _READ_FILE_XML,
     {"none": ("Not `<|tool_call>call:get_time{}<tool_call|>` but:", None, None, [("read_file", {"path": "/x"})]),
      "medium": ("Not `<|tool_call>call:get_time{}<tool_call|>` but:\n" + _READ_FILE_XML, None, None, [])}),
    ("<think>\nplan\n</think>\n" + _READ_FILE_XML + "\nDone.", (_READ_FILE_XML + "\nDone.", None, "plan", [])),
    # Review gtc-r2, Opus N2: reasoning the template opened that starts with Gemma 4's own opener; and replies that
    # start with a Gemma 4 marker. Behind these templates' exact count (no Gemma 4 tail) the Gemma 4 reader does not
    # engage.
    ("<|channel>thought is how Gemma opens; I am Qwen.\n</think>\n\nAnswer: no.",
     ("Answer: no.", None, "<|channel>thought is how Gemma opens; I am Qwen.", [])),
    ("<|channel>thought opens, <channel|> closes.\n</think>\n\nAnswer: both.",
     ("Answer: both.", None, "<|channel>thought opens, <channel|> closes.", [])),
    (GCALL, (GCALL, None, None, [])),
    ("<|channel>thought\nThe time.<channel|>" + GCALL, ("<|channel>thought\nThe time.<channel|>" + GCALL, None, None, [])),
]


@pytest.mark.parametrize("reply,expected", QWEN_CORPUS, ids=[f"reply-{i}" for i in range(len(QWEN_CORPUS))])
@pytest.mark.parametrize("effort", ["medium", "none"])
@pytest.mark.parametrize("name", sorted(QWEN_TEMPLATES))
def test_a_qwen_reply_is_read_as_the_target_reads_it_and_goes_back_with_its_arguments(tmp_path, monkeypatch, name,
                                                                                    effort, reply, expected):
    """The owner's choice for this reader: the shipped presets' parsing does not change by a byte, but for the repair he
    chose on 06.12 (review nv-r13): a call on its own line after the reply's words runs, the words its content. On
    each shipped preset's template and the stand's, with reasoning on (the prompt opens ``<think>``) and off (it
    writes the empty one), the reply reads as the target reads it, and the next request, its call replayed, renders
    as the template renders the call's arguments as objects: byte for byte the target's render on ``qwen38-27b`` and
    the stand's, the parameters the target dropped on the other two (#4775); the one change on that wire besides is
    the documented switch Main's own work sends (``enable_thinking`` true at medium)."""
    from ouroboros.local_model_server import served_formatter_call

    render = _vendor_render(QWEN_TEMPLATES[name])
    expected = expected[effort] if isinstance(expected, dict) else expected
    tools = [_tool("read_file", {"path": {"type": "string"}, "limit": {"type": "integer"}}), _tool("get_time")]
    ask = _local_lane(tmp_path, monkeypatch, [reply, reply], template=QWEN_TEMPLATES[name])
    rows = [{"role": "user", "content": "Read /x."}]
    message, payload = ask(rows, tools, effort=effort)
    assert (message["content"], message.get("reasoning"), message.get("reasoning_content"), _calls(message)) == expected
    assert set(message) <= {"role", "content", "tool_calls", "reasoning", "reasoning_content"}
    follow = rows + [message] + [{"role": "tool", "tool_call_id": call["id"], "content": "ok"}
                                 for call in message.get("tool_calls") or []]
    _next, payload = ask(follow, tools, effort=effort)
    vendor = _as_the_vendor_reads(payload)
    rendered = served_formatter_call(render)(None, **vendor)
    assert rendered == render(None, **{**vendor, "messages": _object_rows(vendor["messages"])})
    if name not in _DROPPED_ON_TEXT or not expected[3]:
        assert rendered == _the_targets_formatter_call(render)(None, **vendor)
    assert payload.get("extra_body") == {"chat_template_kwargs": {"enable_thinking": effort != "none"}}


@pytest.mark.parametrize("reply,gemma4,targets", [
    ("<|channel>thought is how Gemma opens; I am Qwen.\n</think>\n\nAnswer: no.",
     ("", "is how Gemma opens; I am Qwen.\n</think>\n\nAnswer: no.", []),
     ("Answer: no.", "<|channel>thought is how Gemma opens; I am Qwen.", [])),
    ("<|channel>thought opens, <channel|> closes.\n</think>\n\nAnswer: both.",
     (" closes.\n</think>\n\nAnswer: both.", "opens,", []),
     ("Answer: both.", "<|channel>thought opens, <channel|> closes.", [])),
], ids=["thought-never-closed", "thought-closed"])
def test_the_prompts_own_start_of_the_reply_decides_which_reader_reads_it(tmp_path, monkeypatch, reply, gemma4,
                                                                         targets):
    """Review gtc-r2, Opus N2. Behind a Qwen preset's exact count (its prompt did not end as Gemma 4's do), a reply
    starting with Gemma 4's opener is Qwen's reasoning and reads as the target reads it; where no exact count says how
    the prompt ended, its first marker is Gemma 4's and the Gemma 4 reader reads it, whatever model wrote it."""
    for template, expected in ((QWEN_TEMPLATES["qwen36-35b-a3b"], targets), (None, gemma4)):
        ask = _local_lane(tmp_path, monkeypatch, [reply], template=template)
        message, _payload = ask([{"role": "user", "content": "go"}], [_tool("get_time")])
        assert _shown(message) == expected, template


def test_setups_test_reads_a_gemma4_call_in_the_mode_main_works_in(monkeypatch, tmp_path):
    """The Settings and setup Test reads its tool-call reply through the lane's two readers, and asks it in Main's
    mode: the template switch at the owner's working effort (true at medium, false at none) with room for the thought
    a reasoning model writes first, so a Gemma 4 call passes as Main gets it, after a thought or after the empty one
    Gemma 4 writes with reasoning off; a Qwen call as before."""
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
            ("medium", True, "<|channel>thought\nThe tool tells the time.<channel|>" + GCALL),
            ("medium", True, GCALL),
            ("none", False, "<|channel>thought\n<channel|>" + GCALL),
            ("medium", True, "The tool tells the time.\n</think>\n\n<tool_call>\n<function=get_time>\n</function>\n"
                             "</tool_call>")):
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
        assert tool["max_tokens"] == 1024


@pytest.mark.parametrize("call_id,own", [
    ("call_gemma4_0", True), ("call_gemma4_12", True), ("call_gemma4_from_provider", False), ("call_gemma4_", False),
    ("xcall_gemma4_0", False), ("call_gemma4_0x", False), ("call_gemma4_٣", False), ("call_local_0", False),
    (None, False),
])
def test_only_the_readers_own_call_ids_replay_as_objects_and_every_call_keeps_its_parameter(call_id, own):
    """Review gtc-r3, Astra: only the id form the Gemma 4 reader issues, ``call_gemma4_<digits>`` as a whole, marks a
    call it read. Another server's id that merely starts the same way replays as the target replays it, except on the
    templates whose text render drops the arguments: there every call is its object (#4775), so on each Qwen
    template, the shipped Qwen3.5-9B and Qwen3.6-35B-A3B presets' included, the call keeps its parameter."""
    from ouroboros.local_model_server import object_tool_arguments, served_formatter_call

    rows = [{"role": "user", "content": "What time is it in UTC?"}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": "get_time", "arguments": '{ "zone" : "UTC" }'}}]},
        {"role": "tool", "tool_call_id": call_id, "content": "10:30"}, {"role": "user", "content": "Next."}]
    converted = object_tool_arguments(rows, read_as_gemma4=True)
    assert isinstance(converted[1]["tool_calls"][0]["function"]["arguments"], dict) is own
    every = object_tool_arguments(rows, read_as_gemma4=True, every=True)
    arguments = every[1]["tool_calls"][0]["function"]["arguments"]
    assert (arguments, str(arguments)) == ({"zone": "UTC"}, '{ "zone" : "UTC" }')
    vendor = {"messages": rows, "tools": [_tool("get_time", {"zone": {"type": "string"}})], "enable_thinking": False}
    for name, path in sorted(QWEN_TEMPLATES.items()):
        render = _vendor_render(path)
        rendered = served_formatter_call(render)(None, **vendor)
        assert "<function=get_time>\n<parameter=zone>\nUTC\n</parameter>" in rendered, name
        if not own and name not in _DROPPED_ON_TEXT:
            assert rendered == _the_targets_formatter_call(render)(None, **vendor), name


_TWO_MODE_TEMPLATE = FIXTURES / "mradermacher-qwen3.5-9b-heretic-chat-template.jinja"


def _replay_rows(values, call_id="call_local_0", name="note"):
    """A conversation whose one replayed call has ``values`` as its arguments' JSON text."""
    return [{"role": "user", "content": "Report."}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(values)}}]},
        {"role": "tool", "tool_call_id": call_id, "content": "ok"}]


@pytest.mark.parametrize("values", [{"target": 3}, {"target": "3"}, {"display name": "Dotted"}, {"nullable": None},
                                    {"text": "The XML closing tag is </parameter> here."}])
def test_a_template_that_prints_the_text_whole_keeps_the_targets_call_and_its_values(values):
    """Review qr-r1, Astra (high): a Qwen3.5 fine-tune's template (two GGUFs of the corpus) prints a call whose
    arguments are text as one JSON object and an object as ``<parameter=…>`` lines, where ``3`` and ``"3"``, a value
    holding ``</parameter>``, a key with a space and a null cannot be read back. Its text render shows the arguments,
    so it gets the text, as on the target: the prompt is the target's and reads back as the call that was made."""
    from ouroboros.llm import LLMClient
    from ouroboros.local_model_server import served_formatter_call

    tools = [_tool("note", {"target": {"type": ["integer", "string"]}, "text": {"type": "string"},
                            "display name": {"type": "string"}, "nullable": {"type": ["null", "integer"]}})]
    render = _vendor_render(_TWO_MODE_TEMPLATE)
    rendered = served_formatter_call(render)(None, messages=_replay_rows(values), tools=tools)
    assert rendered == _the_targets_formatter_call(render)(None, messages=_replay_rows(values), tools=tools)
    turn = rendered.split("Report.", 1)[1]
    block = turn[turn.index("<tool_call>"):turn.index("</tool_call>") + len("</tool_call>")]
    message = LLMClient._parse_tool_calls_from_content({"role": "assistant", "content": block}, {"note"},
                                                       {"note": tools[0]["function"]["parameters"]})
    assert _calls(message) == [("note", values)]


def test_a_number_and_its_string_stay_two_requests_on_that_template():
    from ouroboros.local_model_server import served_formatter_call

    tools = [_tool("note", {"target": {"type": ["integer", "string"]}})]
    render = served_formatter_call(_vendor_render(_TWO_MODE_TEMPLATE))
    number, string = (render(None, messages=_replay_rows({"target": value}), tools=tools) for value in (3, "3"))
    assert number != string


@pytest.mark.parametrize("path", [GEMMA4_TEMPLATE, GOOGLE_GEMMA4_TEMPLATE], ids=["unsloth", "google"])
def test_on_gemma4_a_foreign_call_goes_as_its_text_and_the_readers_own_as_its_object(path):
    """Review qr-r1, Astra (high): in Gemma 4's notation a foreign call's string holding Gemma's own delimiter and a
    call with two arguments print alike. Gemma 4's text render shows the arguments, so a call the Gemma 4 reader did
    not read goes as its text, the target's two requests; the reader's own calls go as objects, as on the target."""
    from ouroboros.local_model_server import served_formatter_call

    tools = [_tool("note", {"note": {"type": "string"}, "tag": {"type": "string"}})]
    render = _vendor_render(path)
    served, target = served_formatter_call(render), _the_targets_formatter_call(render)
    left, right = {"note": f"A{Q},tag:{Q}B"}, {"note": "A", "tag": "B"}
    foreign = [served(None, messages=_replay_rows(values, "from-other-model"), tools=tools) for values in (left, right)]
    assert foreign[0] != foreign[1]
    assert foreign == [target(None, messages=_replay_rows(values, "from-other-model"), tools=tools)
                       for values in (left, right)]
    own = served(None, messages=_replay_rows(right, "call_gemma4_0"), tools=tools)
    assert own == render(None, messages=_object_rows(_replay_rows(right, "call_gemma4_0")), tools=tools)
    assert f"call:note{{note:{Q}A{Q},tag:{Q}B{Q}}}" in own


def test_a_template_that_prints_only_text_arguments_prints_the_whole_call(tmp_path):
    """Review qr-r1, Astra (medium): a template that prints a call only when its arguments are a string printed
    nothing for an object without failing, so the call was lost; it gets the text and prints the call whole."""
    from ouroboros.local_model_server import served_formatter_call

    path = tmp_path / "guarded.jinja"
    path.write_text("USER|{% for m in messages %}{% for c in m.tool_calls or [] %}"
                    "{% if c.function.arguments is string %}<tool_call>{\"name\":\"{{ c.function.name }}\","
                    "\"arguments\":{{ c.function.arguments }}}</tool_call>{% endif %}{% endfor %}{% endfor %}|NEXT",
                    encoding="utf-8")
    rendered = served_formatter_call(_vendor_render(path))(None, messages=_replay_rows({"text": "hi"}))
    assert rendered == 'USER|<tool_call>{"name":"note","arguments":{"text": "hi"}}</tool_call>|NEXT'


def test_the_control_render_runs_once_per_formatter():
    """The evidence that a template prints the arguments only as an object is one control render per form and
    formatter (the text's, then, as the text drops them here, the object's), kept with it: further requests on that
    formatter render once each, another formatter renders its own controls once."""
    from ouroboros.local_model_server import _CONTROL, served_formatter_call

    render, controls = _vendor_render(QWEN_TEMPLATES["qwen35-9b"]), []

    def counted(self, *, messages, **kwargs):
        if messages[1]["tool_calls"][0]["id"] == _CONTROL[1]["tool_calls"][0]["id"]:  # the text or object control
            controls.append(self)
        return render(self, messages=messages, **kwargs)

    served, first, second = served_formatter_call(counted), SimpleNamespace(), SimpleNamespace()
    tools = [_tool("read_file", {"path": {"type": "string"}})]
    for formatter in (first, first, first, second):
        rendered = served(formatter, messages=_replay_rows({"path": "/x"}, name="read_file"), tools=tools)
        assert "<function=read_file>\n<parameter=path>\n/x\n</parameter>" in rendered
    assert controls == [first, first, second, second]


def _guarded_rows(values):
    return [{"role": "user", "content": "Go."}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_control_0", "type": "function",
         "function": {"name": "control", "arguments": json.dumps(values)}}]},
        {"role": "tool", "tool_call_id": "call_control_0", "content": "ok"}]


def test_a_template_that_spells_the_argument_its_own_way_keeps_the_whole_call(tmp_path):
    """Review qr-r2, Astra (high): an XML template that writes a hyphen as ``&#45;`` kept the control's argument, but
    not its literal spelling, and was switched to objects, which its string-only branch prints as nothing: every
    replayed call vanished. A formatter is switched only on positive evidence, the value present in the object render;
    this one keeps the text, the target's bytes."""
    from ouroboros.local_model_server import served_formatter_call

    path = tmp_path / "xml.jinja"
    path.write_text("<history>{% for m in messages %}{% for c in m.tool_calls or [] %}"
                    "{% set a = c.function.arguments %}"
                    "{% if a is string %}<call name=\"{{ c.function.name|e }}\">{{ a|e|replace('-', '&#45;') }}</call>"
                    "{% endif %}{% endfor %}{% endfor %}</history>", encoding="utf-8")
    render = _vendor_render(path)
    for values in ({"control": "one-two"}, {"control": "Paris"}):
        rendered = served_formatter_call(render)(None, messages=_guarded_rows(values))
        assert rendered == _the_targets_formatter_call(render)(None, messages=_guarded_rows(values))
        assert rendered.startswith('<history><call name="control">')


def test_the_control_declares_its_function_as_a_tool_tasks_request_does(tmp_path):
    """Review qr-r2, Astra: a template that prints calls only when tools are declared printed the control in neither
    form and was switched; a replayed call exists only in a request that declares tools, and the control declares
    its own, so this template keeps the text and the whole call."""
    from ouroboros.local_model_server import served_formatter_call

    path = tmp_path / "declared.jinja"
    path.write_text("USER|{% for m in messages %}{% for c in m.tool_calls or [] %}{% set a = c.function.arguments %}"
                    "{% if tools %}{% if a is string %}<call>{{ a }}</call>{% endif %}{% endif %}{% endfor %}"
                    "{% endfor %}|NEXT", encoding="utf-8")
    rendered = served_formatter_call(_vendor_render(path))(None, messages=_replay_rows({"text": "hi"}),
                                                          tools=[_tool("note", {"text": {"type": "string"}})])
    assert rendered == 'USER|<call>{"text": "hi"}</call>|NEXT'


def test_a_template_that_shows_the_value_in_neither_form_keeps_the_text(tmp_path):
    """Review qr-r2, Astra (medium): 15 templates of the corpus print the control's value in neither form (the call's
    name only, as Phi-3.5's or SmolLM3's); only the seven that print it from the object are switched, the others are
    served as the target serves them, with no object attempt per request."""
    from ouroboros.local_model_server import served_formatter_call

    path = tmp_path / "names.jinja"
    path.write_text("{% for m in messages %}{% for c in m.tool_calls or [] %}<call>{{ c.function.name }}</call>"
                    "{% endfor %}{% endfor %}", encoding="utf-8")
    formatter, attempts, render = SimpleNamespace(), [], _vendor_render(path)

    def noted(self, *, messages, **kwargs):
        attempts.append(type(messages[1]["tool_calls"][0]["function"]["arguments"]))
        return render(self, messages=messages, **kwargs)

    assert served_formatter_call(noted)(formatter, messages=_replay_rows({"text": "hi"})) == "<call>note</call>"
    assert formatter._ouroboros_text_drops_arguments is False and attempts[-1] is str


def test_a_json_array_of_arguments_stays_text():
    """Review qr-r1, Fable G (S6): only a JSON object becomes an object; an array stays the text it was, also where a
    template's text render drops the arguments."""
    from ouroboros.local_model_server import object_tool_arguments

    rows = [{"role": "user", "content": "U"}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_gemma4_0", "type": "function", "function": {"name": "note", "arguments": "[1, 2]"}}]}]
    assert object_tool_arguments(rows) == rows
    assert object_tool_arguments(rows, read_as_gemma4=True, every=True) == rows


@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "get_time"}}],
                         ids=["required", "named"])
def test_a_call_in_the_text_is_read_whenever_the_request_does_not_forbid_tools(tmp_path, monkeypatch, choice):
    """Review qr-r1, Fable G (L2): only ``tool_choice`` none keeps a call written in the text as text (#4806)."""
    ask = _local_lane(tmp_path, monkeypatch, [QCALL])
    message, payload = ask([{"role": "user", "content": "Time?"}], [_tool("get_time")], tool_choice=choice)
    assert payload["tool_choice"] == choice and _shown(message) == ("", "", [("get_time", {})])


def test_reasoning_tags_keep_the_old_regexs_unicode_case_folding_before_a_call(tmp_path, monkeypatch):
    """The linear scanner (#4846) matches reasoning tags as the regex it replaced did, Unicode case-insensitively:
    "\u017f" (long s) folds to "s", so ``<rea\u017foning>`` still wraps the reasoning and the declared call after
    it runs."""
    ask = _local_lane(tmp_path, monkeypatch, ["<rea\u017foning>plan</rea\u017foning>\n" + QCALL])
    message, _payload = ask([{"role": "user", "content": "Time?"}], [_tool("get_time")])
    assert _shown(message) == ("", "plan", [("get_time", {})])


@pytest.mark.parametrize("key", ["room ", " room"], ids=["trailing-space", "leading-space"])
def test_a_bare_key_with_whitespace_at_its_edge_keeps_the_call_text(tmp_path, monkeypatch, key):
    """Review gtc-r3, Astra: the template prints every key bare (``escape_keys=False``), so an argument named
    ``"room "`` comes back as ``{room :2}`` and ``" room"`` as ``{ room:2}``; read as ``room`` the call would reach the
    tool under another name. Whitespace between a brace or comma and a bare key, or between a bare key and its colon,
    keeps the reply text, as the quoted spellings of those names already do."""
    tools = [_tool("shape", {"headers": {"type": "object"}})]
    printed = _gemma4_turn(_vendor_render(GEMMA4_TEMPLATE), [("shape", {"headers": {key: 2}})])
    quoted = f"<|tool_call>call:shape{{headers:{{{Q}{key}{Q}:2}}}}<tool_call|>"
    ask = _local_lane(tmp_path, monkeypatch, [printed, quoted])
    for reply in (printed, quoted):
        message, _payload = ask([{"role": "user", "content": "go"}], tools)
        assert _shown(message) == (reply, "", []), reply


@pytest.mark.parametrize("arguments,read", [
    ("{room:2}", {"room": 2}), ("{a:1,b:2}", {"a": 1, "b": 2}), (f"{{a:1,{Q}b{Q}:2}}", {"a": 1, "b": 2}),
    (f"{{ {Q}b{Q}:2}}", {"b": 2}), ("{a: 1 ,b:2 }", {"a": 1, "b": 2}), ("{ }", {}),
    ("{a:1, b:2}", None), ("{ a:1}", None), ("{a :1}", None), ("{a:1,b\t:2}", None), ("{a:1,\nb:2}", None),
], ids=["bare", "two-bare", "quoted-after-comma", "space-before-quoted", "space-around-values", "empty-object",
        "space-before-second-bare", "space-before-first-bare", "space-before-colon", "tab-before-colon",
        "newline-before-bare"])
def test_whitespace_is_formatting_only_where_no_bare_key_can_hold_it(arguments, read):
    """Around a value, or before a quoted key, whitespace cannot belong to a name and is formatting; at a bare key's
    edges it could, so the call stays text there."""
    reply = f"<|tool_call>call:shape{arguments}<tool_call|>"
    assert _read(reply, declared=("shape",)) == (("", "", [("shape", read)]) if read is not None else (reply, "", []))


@pytest.mark.parametrize("reply,visible", [
    ("<|tool_call>call:other{}<tool_call|>\n  ", "<|tool_call>call:other{}<tool_call|>\n  "),
    ("<|channel>thought\nPlan<channel|>\n\n    total = 4\n    print(total)\n", "\n\n    total = 4\n    print(total)\n"),
    ("\n" + GCALL + " Done.\n", "\n" + GCALL + " Done.\n"),
    ("<|channel>thought\nPlan<channel|>  It is noon.  \n", "  It is noon.  \n"),
], ids=["refused-call", "indented-answer-after-a-thought", "words-after-a-call", "answer-with-edge-spaces"])
def test_a_gemma4_reply_that_stays_text_keeps_its_own_bytes(tmp_path, monkeypatch, reply, visible):
    """Review gtc-r3, Astra: what the reader leaves as text is the reply's own substring after its thought, unchanged:
    a code block's first indentation, trailing whitespace and the last newline included."""
    ask = _local_lane(tmp_path, monkeypatch, [reply], template=GEMMA4_TEMPLATE)
    message, _payload = ask([{"role": "user", "content": "Show the notation."}], [_tool("get_time")])
    assert not _calls(message) and message["content"] == visible


@pytest.mark.parametrize("reply,visible", [
    ("    " + GCALL, "    " + GCALL), ("\t" + GCALL, "\t" + GCALL), ("\n    " + GCALL, "\n    " + GCALL),
    ("  \t" + GCALL, "  \t" + GCALL),
    ("<|channel>thought\nPlanning.<channel|>\n\n    " + GCALL, "\n\n    " + GCALL),
    ("<|channel>thought\nPlanning.<channel|>    " + GCALL, "    " + GCALL),
    ("<|channel>thought\nPlanning.<channel|>\t" + GCALL, "\t" + GCALL),
], ids=["four-spaces", "tab", "newline-then-four-spaces", "spaces-and-tab", "after-a-thought-on-its-own-line",
        "after-a-thought-on-its-line", "tab-after-a-thought"])
def test_a_first_marker_indented_as_markdown_code_keeps_the_reply_text(tmp_path, monkeypatch, reply, visible):
    """Review gtc-r3, Astra: four columns of spaces or a tab before the first marker, where the reply's visible text
    starts or a line of it does, make it a Markdown code line: an example, not a call."""
    ask = _local_lane(tmp_path, monkeypatch, [reply], template=GEMMA4_TEMPLATE)
    message, _payload = ask([{"role": "user", "content": "Show the notation."}], [_tool("get_time")])
    assert not _calls(message) and message["content"] == visible


@pytest.mark.parametrize("reply", [
    "\n\n" + GCALL, "   " + GCALL, "\n   " + GCALL, GCALL + "\n  ",
    "<|channel>thought\nPlan.<channel|>\n\n   " + GCALL, "<|channel>thought\nPlan.<channel|>" + GCALL + "\n",
], ids=["newlines", "three-spaces", "newline-then-three-spaces", "trailing-whitespace", "three-spaces-after-a-thought",
        "newline-after-the-call"])
def test_newlines_and_up_to_three_spaces_around_whole_calls_are_formatting(tmp_path, monkeypatch, reply):
    ask = _local_lane(tmp_path, monkeypatch, [reply], template=GEMMA4_TEMPLATE)
    message, _payload = ask([{"role": "user", "content": "What time is it?"}], [_tool("get_time")])
    assert _calls(message) == [("get_time", {})] and message["content"] is None


@pytest.mark.parametrize("suffix", ["<|channel>", "<channel|>", "<|channel>thought\n<channel|>"])
def test_only_whitespace_may_follow_the_last_call(tmp_path, monkeypatch, suffix):
    """Review gtc-r3, Astra: llama.cpp's own Gemma 4 vectors end a call batch only with its last ``<tool_call|>``
    (test-chat.cpp 3156-3353); its stray-marker vectors are answers without calls (3359-3381). A marker after the last
    call keeps the reply text."""
    reply = GCALL + suffix
    ask = _local_lane(tmp_path, monkeypatch, [reply], template=GEMMA4_TEMPLATE)
    message, _payload = ask([{"role": "user", "content": "What time is it?"}], [_tool("get_time")])
    assert _shown(message) == (reply, "", [])


@pytest.mark.parametrize("name", ["qwen2.5-7b-instruct", "llama-3.1-8b-instruct"])
@pytest.mark.parametrize("effort", ["medium", "none"])
def test_behind_another_templates_exact_count_a_gemma4_example_stays_text(tmp_path, monkeypatch, name, effort):
    """Review gtc-r3, Astra: with an exact count the Gemma 4 reader engages only behind a prompt that ended as Gemma 4's
    own templates end one. Qwen2.5's prompt ends with ``<|im_start|>assistant\\n`` and Llama 3.1's with its assistant
    header, so a whole Gemma 4 example their model writes stays text, as on the target."""
    ask = _local_lane(tmp_path, monkeypatch, [GCALL], template=FIXTURES / f"llama-cpp-{name}-chat-template.jinja")
    message, _payload = ask([{"role": "user", "content": "Show the notation."}], [_tool("get_time")], effort=effort)
    assert _shown(message) == (GCALL, "", [])


@pytest.mark.parametrize("reply,called", [
    (GCALL, False),
    ("<|channel>thought is a literal Gemma marker.\n</think>\n\n<tool_call>\n<function=get_time>\n</function>\n"
     "</tool_call>", True),
    ("Let me check.\n<tool_call>\n<function=get_time>\n</function>\n</tool_call>", False),
    (QCALL, True),
    ("<tool_call>\n<function=note>\n<parameter=text>\n</think>\n</parameter>\n</function>\n</tool_call>\n" + QCALL, False),
    ("    <think>\nThe example ends with </think> here.\n" + QCALL, False),
    ("Markdown example:\n~~~xml\n\t~~~\n</think>\nThe example is:\n" + QCALL, False),
    ("Markdown example:\n\n\t```xml\n\n</think>\n" + QCALL, True),
    ('<tool_call>{"name":"note","arguments":{}}</tool_call>\n<tool_call> is an XML tag.\n</think>\n' + QCALL, True),
    ('<tool_call>{"name":"note","arguments":{}}</tool_call>\n' + QCALL, False),
    ("Let me check.\n<tool_call>\n<function=note>\n<parameter=text>\n</think>\n</parameter>\n</function>\n</tool_call>\n"
     + QCALL, False),
    ("Real plan.\n</think>\nLet me check.\n<tool_call>\n<function=note>\n<parameter=text>\n</think>\n</parameter>\n"
     "</function>\n</tool_call>\n" + QCALL, False),
], ids=["a-gemma4-example", "a-qwen-call-after-a-gemma4-marker", "a-call-inside-the-thought-the-template-opened",
        "only-a-call-where-the-template-opened-the-thought", "a-refused-call-holding-a-closing-line-then-get_time",
        "a-code-indented-opening-tag-and-a-closing-tag-in-a-sentence", "a-tab-before-a-fences-closing-marker",
        "a-tab-before-a-fence-marker-is-a-code-line", "a-refused-example-and-marker-words-in-the-thought-then-get_time",
        "a-refused-call-then-get_time-is-a-whole-package",
        "words-then-a-refused-call-holding-a-closing-line-then-get_time",
        "a-closing-line-then-words-and-a-refused-call-holding-one-then-get_time"])
def test_setups_test_reads_its_reply_as_the_chat_does_from_its_own_requests_count(monkeypatch, tmp_path, reply, called):
    """Review gtc-r3, Astra: on the shipped Qwen3.5-9B Setup's Test and the chat read one reply alike. The Test takes
    the exact count of the very request it sends and hands its facts to the reader calls the lane makes, so a Gemma 4
    example is no call and a Qwen call whose reasoning starts with a Gemma 4 marker is one, in both; a call written
    after words inside the thought the template opened (Main's mode, reasoning on) is none in either (review nv-r15),
    and a reply that is only the call is one in both, though that thought never closes (review nv-r16). Review nv-r17
    (Astra's Setup probes): a package whose first call is refused is no call though a ``</think>`` line stands in that
    call's argument; a ``<think>`` indented as code opens no thought of the reply's own, so a ``</think>`` inside a
    sentence closes none; a tab before a fence's marker makes a code line, neither closing a fence nor opening one.
    Review nv-r18 (5): a refused example and marker words inside the thought are no whole package, so the call after
    the thought's real closing line passes the Test; the refused call right before the offered one still fails it;
    (4) so does that package after words, whose refused call's argument holds a ``</think>`` line, with or without a
    real closing line before the words."""
    from ouroboros import config, llm_attempt, local_model, settings_scales
    from ouroboros import model_concurrency as mc
    from ouroboros.local_model_probe import run_tool_calling_test
    from ouroboros.local_model_server import input_fingerprint, served_formatter_call
    from ouroboros.local_reply_grammar import gemma4_tail

    template = QWEN_TEMPLATES["qwen35-9b"]
    ask = _local_lane(tmp_path, monkeypatch, [reply], template=template)
    chat, _payload = ask([{"role": "user", "content": "What time is it? Use the get_time tool."}], [_tool("get_time")])
    assert bool(_calls(chat)) is called
    render, counted = served_formatter_call(_vendor_render(template)), []

    def measure(payload, expected_port=None):
        counted.append((copy.deepcopy(payload), expected_port))
        prompt = render(None, **_as_the_vendor_reads(payload))
        return {"supported": True, "input_is_exact": True, "input_tokens": 100, "context_window": 80000,
                "process_id": 4242, "native_input_sha256": input_fingerprint(payload), "output_limit_enforced": True,
                "reasoning_included_in_limit": True, "gemma4_tail": gemma4_tail(prompt),
                "think_opened": prompt.rstrip(" \t\r\n").endswith("<think>")}

    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(measure_prepared_input=measure))
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TOTAL_BUDGET", "10")
    monkeypatch.delenv("OUROBOROS_MODEL_MAX_CONCURRENCY", raising=False)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    monkeypatch.setattr(settings_scales, "effort_range", lambda settings=None: {
        "min": "low", "recommended": "medium", "max": "high"})
    mc.reset_for_tests()
    sent = []

    class Completions:
        def create(self, **payload):
            sent.append(payload)
            message = SimpleNamespace(content=reply if payload.get("tools") else "Hello", tool_calls=None)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(completion_tokens=1))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_kwargs: SimpleNamespace(
        chat=SimpleNamespace(completions=Completions()))))
    result = run_tool_calling_test(8766)
    assert result["tool_call_ok"] is called
    assert [(payload, port) for payload, port in counted] == [(sent[-1], 8766)]  # the very request it sent, counted
    assert measure(sent[-1])["think_opened"] is True  # Main's mode on this template: the prompt ends inside a thought


@pytest.mark.parametrize("reply,shown", [
    (f"<|tool_call>call:note{{text:{Q}{QCALL}{Q}}}<tool_call|>",
     (f"<|tool_call>call:note{{text:{Q}{QCALL}{Q}}}<tool_call|>", "", [])),
    (f"<|tool_call>call:get_time{{text:{Q}{QCALL}", (f"<|tool_call>call:get_time{{text:{Q}{QCALL}", "", [])),
    ("<|channel>thought\nplan<channel|>" + QCALL, (QCALL, "plan", [])),
    (GCALL + " and then " + QCALL, (GCALL + " and then " + QCALL, "", [])),
], ids=["refused-call-quoting-a-qwen-call", "cut-string-quoting-a-qwen-call", "thought-then-a-qwen-call",
        "words-then-a-qwen-call"])
def test_text_the_gemma4_reader_keeps_is_not_read_again_as_qwen(tmp_path, monkeypatch, reply, shown):
    """Review gtc-r3, Fable F (her mutation L2): what the Gemma 4 reader returns, calls or text, is the reading; the
    Qwen reader does not read that text again. A whole Qwen call written after a Gemma 4 thought stays text (the Qwen
    reader would run it), and so does one quoted inside a refused or cut Gemma 4 call or after words."""
    ask = _local_lane(tmp_path, monkeypatch, [reply], template=GEMMA4_TEMPLATE)
    message, _payload = ask([{"role": "user", "content": "Note this."}], [_tool("get_time")])
    assert _shown(message) == shown


@pytest.mark.parametrize("reply,shown", [
    ("<|channel><|channel>thought\nplan<channel|>" + GCALL, ("", "plan", [("get_time", {})])),
    ("<|channel><|channel><|channel>thought\nplan<channel|>" + GCALL, ("", "plan", [("get_time", {})])),
    ("<|channel>thought\none<channel|><|channel><|channel>thought\ntwo<channel|>" + GCALL,
     ("", "one\n\ntwo", [("get_time", {})])),
    ("<|channel>\n<|channel>thought\nplan<channel|>" + GCALL, ("<|channel>\n<|channel>thought\nplan<channel|>" + GCALL,
                                                             "", [])),
    ("<|channel>" + GCALL, ("<|channel>" + GCALL, "", [])),
    ("<|channel><|channel> opens a channel.", ("<|channel><|channel> opens a channel.", "", [])),
], ids=["bare-opener-then-thought", "two-bare-openers", "bare-opener-before-a-second-thought",
        "bare-opener-a-line-before", "bare-opener-before-a-call", "bare-openers-before-words"])
def test_a_bare_opener_right_before_a_leading_thought_is_dropped_as_llama_cpp_drops_it(reply, shown):
    """Review gtc-r3, Fable C12: a bare ``<|channel>`` directly before a leading thought is no text of the reply;
    llama.cpp's grammar drops such openers there (gemma4.cpp 344-345) and its own vector is a reply that starts so
    (test-chat.cpp 3378), so the thought and the calls after it read as without it. Anywhere else a bare opener keeps
    the reply text."""
    assert _read(reply) == shown


_INDENTED_EXAMPLES = [
    "    <|channel> Gemma\n    </think>\n    " + QCALL,
    f"    <|tool_call>call:example{{text:{Q}before\n    </think>\n    after{Q}}}<tool_call|>\n",
    QCALL,
]


@pytest.mark.parametrize("tool_choice", ["auto", "none"])
@pytest.mark.parametrize("reply", _INDENTED_EXAMPLES, ids=["indented-qwen-call", "indented-unknown-gemma4-call",
                                                           "a-qwen-call"])
def test_behind_a_gemma4_tail_only_the_gemma4_reader_reads_the_reply(tmp_path, monkeypatch, reply, tool_choice):
    """Review gtc-r4, Astra: where the exact count says the prompt ended as Gemma 4's own template ends one, the reply
    is the Gemma 4 reader's alone. What it admits no call in is the reply's text, verbatim; it is not handed on to the
    Qwen reader, which would run a Qwen call (even under ``tool_choice`` none) or take a ``</think>`` for a thought's
    end."""
    ask = _local_lane(tmp_path, monkeypatch, [reply], template=GEMMA4_TEMPLATE)
    message, payload = ask([{"role": "user", "content": "Show the notation."}], [_tool("get_time")],
                           tool_choice=tool_choice)
    assert payload["tool_choice"] == tool_choice and _shown(message) == (reply, "", [])


@pytest.mark.parametrize("reply,shown", [
    (_INDENTED_EXAMPLES[0], (QCALL, "<|channel> Gemma", [])),  # its call line is Markdown code (review nv-r13)
    (_INDENTED_EXAMPLES[1], (f"after{Q}}}<tool_call|>", f"<|tool_call>call:example{{text:{Q}before", [])),
], ids=["indented-qwen-call", "indented-unknown-gemma4-call"])
def test_without_an_exact_count_a_reply_the_gemma4_reader_refuses_is_read_as_on_the_target(
        tmp_path, monkeypatch, reply, shown):
    """The other direction (the disclosed limit): with no exact count there is no tail to say whose prompt it was, and
    a reply that does not start with a Gemma 4 marker is read by the Qwen reader (notes: the same two replies through
    origin/ouroboros's own reading gave these results, except that it ran the first one's indented call)."""
    ask = _local_lane(tmp_path, monkeypatch, [reply])
    message, _payload = ask([{"role": "user", "content": "Show the notation."}], [_tool("get_time")])
    assert _shown(message) == shown


_SAMPLE = "<|channel>thought\nsample\n<channel|>"


@pytest.mark.parametrize("template", [GEMMA4_TEMPLATE, GOOGLE_GEMMA4_TEMPLATE], ids=["unsloth", "google"])
@pytest.mark.parametrize("thought,visible", [
    ("<|channel>thought\nPlan.<channel|>", "\n\n    <|channel>thought\n    sample\n    <channel|>"),
    ("<|channel>thought\nPlan.<channel|>", "\n\n    <|channel>thought\n    sample\n    <channel|>" + GCALL),
    ("<|channel>thought\nPlan.<channel|>", "\n\t" + _SAMPLE + GCALL),
    ("<|channel>thought\nPlan.<channel|>", "\n\n```\n" + _SAMPLE + GCALL + "\n```\n"),
    ("<|channel>thought\nPlan.<channel|>", "\n```gemma\n" + GCALL + "\n```"),
    ("", "    " + _SAMPLE + GCALL),
    ("", "```\n" + _SAMPLE + GCALL + "\n```"),
    ("", "```\n" + GCALL + "\n```\n"),
], ids=["indented-thought-after-a-thought", "indented-thought-and-call-after-a-thought",
        "tab-indented-thought-after-a-thought", "fenced-thought-and-call-after-a-thought", "fenced-call-after-a-thought",
        "indented-thought-and-call", "fenced-thought-and-call", "fenced-call"])
def test_a_marker_in_a_markdown_code_block_keeps_the_rest_text_after_a_thought_as_at_the_start(
        tmp_path, monkeypatch, template, thought, visible):
    """Review gtc-r4, Astra: a Markdown code block (lines indented four columns or by a tab, or a fence) holds an
    example, after a real leading thought exactly as at the start of the reply: a thought or a call written in it is
    the reply's text, and the real thought before it stays the reasoning."""
    ask = _local_lane(tmp_path, monkeypatch, [thought + visible], template=template)
    message, _payload = ask([{"role": "user", "content": "Show the notation."}], [_tool("get_time")])
    assert _shown(message) == (visible if thought else thought + visible, "Plan." if thought else "", [])


@pytest.mark.parametrize("visible", ["\n \t", " ", "\n"], ids=["newline-space-tab", "no-break-space", "newline"])
def test_a_visible_part_of_only_whitespace_keeps_its_bytes(tmp_path, monkeypatch, visible):
    """Review gtc-r4, Astra: the text after a closed thought is the reply's own substring even when it is only
    whitespace."""
    ask = _local_lane(tmp_path, monkeypatch, ["<|channel>thought\nPlan.<channel|>" + visible], template=GEMMA4_TEMPLATE)
    message, _payload = ask([{"role": "user", "content": "What time is it?"}], [_tool("get_time")])
    assert message["content"] == visible and message["reasoning_content"] == "Plan." and not _calls(message)


# ---------------------------------------------------------------------------------------------------------------------
# The built-in model's first hour on the stand (Qwen3.5-9B Q8_0 on llama-cpp-python 0.3.38): its recorded replies
# (fixtures/local_reasoning/first-hour-qwen35-9b-builtin.json and its README row)
# ---------------------------------------------------------------------------------------------------------------------

FIRST_HOUR = json.loads((FIXTURES / "first-hour-qwen35-9b-builtin.json").read_text(encoding="utf-8"))
SDK_NULLS = ("refusal", "annotations", "audio", "function_call", "tool_calls")
_LIST_FILES = ("Let me look.\n</think>\n\n<tool_call>\n<function=list_files>\n<parameter=path>\n.\n</parameter>\n"
               "<parameter=root>\nuser_files\n</parameter>\n</function>\n</tool_call>")


def _sdk_reply(content=None, calls=()):
    """The SDK's own parsed response, as the built-in server's JSON parses into it: its ``model_dump()`` writes every
    message field it knows, None where the reply had none (``refusal``, ``annotations``, ``audio``, ``function_call``,
    and ``tool_calls`` for a text reply), and ``cached_tokens: None`` in its usage."""
    from openai.types.chat import ChatCompletion, ChatCompletionMessage, ChatCompletionMessageFunctionToolCall
    from openai.types.chat.chat_completion import Choice
    from openai.types.completion_usage import CompletionUsage, PromptTokensDetails

    tool_calls = [ChatCompletionMessageFunctionToolCall(id=f"call_server_{index}", type="function", function={
        "name": name, "arguments": arguments}) for index, (name, arguments) in enumerate(calls)] or None
    return ChatCompletion(id="chatcmpl-local", object="chat.completion", created=0, model="local-model", choices=[
        Choice(index=0, finish_reason="tool_calls" if tool_calls else "stop",
               message=ChatCompletionMessage(role="assistant", content=content, tool_calls=tool_calls))],
        usage=CompletionUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2,
                              prompt_tokens_details=PromptTokensDetails(cached_tokens=None)))


def _null_fields(row):
    return sorted(field for field in SDK_NULLS if field in row and row[field] is None)


def test_the_sdks_empty_fields_go_and_real_values_stay():
    """Only a field the SDK wrote as None goes; a real legacy ``function_call``, an empty list and content stay."""
    from ouroboros.llm_messages import strip_empty_sdk_fields

    legacy = {"role": "assistant", "content": None, "function_call": {"name": "get_time", "arguments": "{}"},
              "refusal": None, "annotations": None, "audio": None, "tool_calls": None}
    assert strip_empty_sdk_fields(legacy) is legacy and legacy == {
        "role": "assistant", "content": None, "function_call": {"name": "get_time", "arguments": "{}"}}
    kept = {"role": "assistant", "content": "", "tool_calls": [], "annotations": [], "refusal": "no"}
    assert strip_empty_sdk_fields(dict(kept)) == kept


@pytest.mark.parametrize("template,reply,calls", [
    ("stand-qwen3.5-9b", (_LIST_FILES,), [("list_files", {"path": ".", "root": "user_files"})]),
    ("gemma4", (GCALL,), [("get_time", {})]),
    ("stand-qwen3.5-9b", (None, [("get_time", "{}")]), [("get_time", {})]),
    ("stand-qwen3.5-9b", ("It is noon.",), []),
    ("stand-qwen3.5-9b", None, None),
], ids=["qwen-call-in-the-text", "gemma4-call", "the-servers-own-call", "text-answer", "recorded-row-of-an-older-history"])
def test_a_reply_the_sdk_parsed_reaches_history_and_the_next_request_without_its_null_fields(
        tmp_path, monkeypatch, template, reply, calls):
    """The first hour's HTTP 500 (c3, 23 rows; ``refused_send`` in the fixture): after a call was read, the next request
    carried the assistant row with the SDK's ``function_call: None`` (and ``refusal``, ``annotations``, ``audio``), which
    llama-cpp-python 0.3.38's request model refuses. Through the lane with the SDK's own parsed responses: a Qwen call
    read from the text, a Gemma 4 call, the server's own calls and a text answer reach history without those nulls, the
    next request carries none where it is counted and where it is sent, nor does the recorded row an older history
    keeps, and the usage keeps its own ``cached_tokens: None``."""
    path = GEMMA4_TEMPLATE if template == "gemma4" else QWEN_TEMPLATES[template]
    ask = _local_lane(tmp_path, monkeypatch, ([_sdk_reply(*reply)] if reply else []) + ["Done."], template=path)
    tools = [_tool("list_files", {"path": {"type": "string"}, "root": {"type": "string"}}), _tool("get_time")]
    start = [{"role": "user", "content": "go"}]
    if reply is None:
        row = FIRST_HOUR["refused_send"]["assistant_row"]  # the row the 500 quoted, as an older history keeps it
        assert _null_fields(row) == ["annotations", "audio", "function_call", "refusal"]
    else:
        row, _payload = ask(start, tools)
        assert (_calls(row), _null_fields(row)) == (calls, [])
        assert ask.usages[-1]["prompt_tokens_details"]["cached_tokens"] is None
    results = [{"role": "tool", "tool_call_id": call["id"], "content": "ok"} for call in row.get("tool_calls") or []]
    _next, payload = ask([*start, row, *results], tools)
    for request in (payload, ask.counted[-1]):
        assert [_null_fields(sent) for sent in request["messages"] if sent["role"] == "assistant"] == [[]]


def test_the_vendors_request_model_takes_the_next_request_it_refused(tmp_path, monkeypatch):
    """llama-cpp-python 0.3.38's own request model (``CreateChatCompletionRequest``): the recorded row as the product
    sent it fails with the seven errors the server reported; the next request the lane now sends after a call read
    from the SDK's own response, and after that recorded row, validates. Skips where the vendor package is absent (the
    default test environment); run against 0.3.38 with its site on the user path."""
    from pydantic import ValidationError

    types = pytest.importorskip("llama_cpp.server.types")
    recorded = FIRST_HOUR["refused_send"]
    assert recorded["message"].startswith("7 validation errors:")
    start, result = [{"role": "user", "content": "go"}], {"role": "tool", "tool_call_id": "call_local_0", "content": "ok"}
    with pytest.raises(ValidationError) as refused:
        types.CreateChatCompletionRequest(model="local-model", messages=[*start, recorded["assistant_row"], result])
    assert len(refused.value.errors()) == 7
    ask = _local_lane(tmp_path, monkeypatch, [_sdk_reply(_LIST_FILES), "Done.", "Done."])
    tools = [_tool("list_files", {"path": {"type": "string"}, "root": {"type": "string"}})]
    read, _payload = ask(start, tools)
    for row in (read, recorded["assistant_row"]):
        _next, payload = ask([*start, row, result], tools)
        request = types.CreateChatCompletionRequest(**{key: value for key, value in payload.items() if key != "extra_body"})
        assert [message["role"] for message in request.messages][-2:] == ["assistant", "tool"]
        assert request.messages[-2]["tool_calls"][0]["function"]["name"] == "list_files"


# A file's words that read as a size refusal (the stand's own refusal sentence, c3 events.jsonl), as a refused row's content.
_SIZE_WORDS = "This model's maximum context length is 80128 tokens."


def _vendor_error_modules(monkeypatch):
    """Stand-ins for what ``install_validation_refusal`` patches, as llama-cpp-python 0.3.38 and FastAPI have them:
    ``RouteErrorHandler.error_message_wrapper`` answers an exception it does not recognize with a 500 that quotes it (a
    request it can read again meets the vendor's own patterns first, here one 400 answer), and FastAPI's
    ``RequestValidationError`` prints and returns its error rows. ``(RequestValidationError, RouteErrorHandler)``."""
    import types

    class RequestValidationError(Exception):
        def __init__(self, errors):
            super().__init__(errors)
            self._errors = list(errors)

        def errors(self):
            return self._errors

        def __str__(self):
            return f"{len(self._errors)} validation errors:\n" + "\n".join(f"  {row}" for row in self._errors)

    class RouteErrorHandler:
        def error_message_wrapper(self, error, body=None):
            if body is not None:  # the vendor's own patterns (a context length, a model path) answer first
                return 400, {"message": "vendor's own words", "type": "invalid_request_error", "param": "messages",
                             "code": "context_length_exceeded"}
            return 500, {"message": str(error), "type": "internal_server_error", "param": None, "code": None}

    fastapi, exceptions = types.ModuleType("fastapi"), types.ModuleType("fastapi.exceptions")
    exceptions.RequestValidationError, fastapi.exceptions = RequestValidationError, exceptions
    package, server, errors = (types.ModuleType(name) for name in ("llama_cpp", "llama_cpp.server",
                                                                   "llama_cpp.server.errors"))
    errors.RouteErrorHandler, server.errors, package.server = RouteErrorHandler, errors, server
    for name, module in (("fastapi", fastapi), ("fastapi.exceptions", exceptions), ("llama_cpp", package),
                         ("llama_cpp.server", server), ("llama_cpp.server.errors", errors)):
        monkeypatch.setitem(sys.modules, name, module)
    return RequestValidationError, RouteErrorHandler


def _refused(RequestValidationError):
    """The first hour's refused row (``refused_send``) with a file's size words as its content, refused by a model that
    wants a tool result there: as pydantic raises it and as FastAPI wraps it for the route."""
    from typing import Literal

    from pydantic import BaseModel, ValidationError

    class ToolResult(BaseModel):
        role: Literal["tool"]
        tool_call_id: str

    with pytest.raises(ValidationError) as refused:
        ToolResult.model_validate({**FIRST_HOUR["refused_send"]["assistant_row"], "content": _SIZE_WORDS})
    rows = [{**row, "loc": ("body", "messages", 1, *row["loc"])} for row in refused.value.errors()]
    return refused.value, RequestValidationError(rows)


def test_a_request_the_servers_model_refuses_is_answered_422_without_its_input(monkeypatch):
    """The decision's 422 (review nv-r13 §1): the owned server answers a request its request model refuses as an invalid
    request, its words naming each refused field without the input the vendor's text quotes; the patch goes on once;
    another error, and an answer the vendor gives itself, stay the vendor's."""
    from ouroboros.local_model_server import install_validation_refusal

    RequestValidationError, RouteErrorHandler = _vendor_error_modules(monkeypatch)
    vendor = RouteErrorHandler.error_message_wrapper
    install_validation_refusal()
    installed = RouteErrorHandler.error_message_wrapper
    install_validation_refusal()
    assert RouteErrorHandler.error_message_wrapper is installed and installed is not vendor
    handler = RouteErrorHandler()
    model_error, route_error = _refused(RequestValidationError)
    for error, at in ((route_error, "body.messages.1."), (model_error, "")):
        assert any(_SIZE_WORDS in str(row["input"]) for row in error.errors())  # what the vendor's text quotes
        status, answer = handler.error_message_wrapper(error=error, body=None)
        assert (status, answer["type"], answer["param"], answer["code"]) == (422, "invalid_request_error", None, None)
        assert answer["message"] == (f"2 validation errors: {at}role: Input should be 'tool' (literal_error); "
                                     f"{at}tool_call_id: Field required (missing)")
    assert handler.error_message_wrapper(error=RuntimeError("boom"), body=None) == (500, {
        "message": "boom", "type": "internal_server_error", "param": None, "code": None})
    assert handler.error_message_wrapper(error=model_error, body=object())[0] == 400  # the vendor's own answer
    import types

    monkeypatch.setitem(sys.modules, "llama_cpp.server.errors", types.ModuleType("llama_cpp.server.errors"))
    install_validation_refusal()  # a vendor without this wrapper starts as it is, its answers its own


def test_the_422_is_a_bad_request_the_loop_does_not_repeat_and_reads_no_size_from(monkeypatch):
    """Through the SDK's own errors: the 422 is a bad request, sent once (the loop's 422 rule), and its words read as no
    size refusal even at any status (the built-in lane's reading); the same refusal quoting its input would read as one.
    The vendor's 500, as the stand recorded it, was an outage the loop repeats, and a 503 still is."""
    import httpx
    import openai

    from ouroboros.llm_attempt import is_size_refusal
    from ouroboros.local_model_server import install_validation_refusal
    from ouroboros.loop_llm_call import classify_llm_exception

    RequestValidationError, RouteErrorHandler = _vendor_error_modules(monkeypatch)
    _model_error, route_error = _refused(RequestValidationError)
    vendor = RouteErrorHandler().error_message_wrapper(error=route_error, body=None)
    install_validation_refusal()
    status, answer = RouteErrorHandler().error_message_wrapper(error=route_error, body=None)
    request = httpx.Request("POST", "http://127.0.0.1:8766/v1/chat/completions")

    def answered(kind, status, answer):
        body = {"error": answer}
        return kind(json.dumps(body), response=httpx.Response(status, json=body, request=request), body=body)

    refused = answered(openai.UnprocessableEntityError, status, answer)
    assert is_size_refusal(refused, any_status=True) is False
    verdict = classify_llm_exception(refused)
    assert (verdict.kind, verdict.retry_same_request, verdict.status_code) == ("bad_request", False, 422)
    quoting = answered(openai.UnprocessableEntityError, 422, {**answer, "message": vendor[1]["message"]})
    assert is_size_refusal(quoting, any_status=True) is True  # why the input stays out of the words
    recorded = answered(openai.InternalServerError, 500, {"message": FIRST_HOUR["refused_send"]["message"],
                                                          "type": "internal_server_error", "param": None, "code": None})
    outage = answered(openai.InternalServerError, 503, {"message": "Service Unavailable", "type": "server_error",
                                                        "param": None, "code": None})
    for failure in (recorded, outage):
        verdict = classify_llm_exception(failure)
        assert (verdict.kind, verdict.retry_same_request) == ("provider_transient", True)


def test_on_the_vendors_own_server_code_a_refused_request_is_answered_422_without_its_input(monkeypatch):
    """The same patch on llama-cpp-python 0.3.38's own ``RouteErrorHandler`` and FastAPI's own error, for the request
    the stand's server refused (its seven errors), its row carrying a file's size words. Skips where the vendor package
    is absent (the default test environment); run against 0.3.38 with its site on the user path."""
    errors = pytest.importorskip("llama_cpp.server.errors")
    exceptions = pytest.importorskip("fastapi.exceptions")
    types = pytest.importorskip("llama_cpp.server.types")
    from pydantic import ValidationError

    from ouroboros.local_model_server import install_validation_refusal

    monkeypatch.setattr(errors.RouteErrorHandler, "error_message_wrapper",
                        errors.RouteErrorHandler.error_message_wrapper)  # put back after the test
    install_validation_refusal()
    row = {**FIRST_HOUR["refused_send"]["assistant_row"], "content": _SIZE_WORDS}
    with pytest.raises(ValidationError) as refused:
        types.CreateChatCompletionRequest(model="local-model", messages=[{"role": "user", "content": "go"}, row])
    route_error = exceptions.RequestValidationError([{**error, "loc": ("body", *error["loc"])}
                                                     for error in refused.value.errors()])
    for error in (route_error, refused.value):
        status, answer = errors.RouteErrorHandler.error_message_wrapper(
            SimpleNamespace(pattern_and_formatters={}), error=error, body=None)
        assert status == 422 and answer["type"] == "invalid_request_error"
        assert answer["message"].startswith("7 validation errors: ") and _SIZE_WORDS not in answer["message"]
        assert "function_call: Input should be a valid dictionary (dict_type)" in answer["message"]


def _server_text(key):
    """The server's own text of a recorded reply, reconstructed as the fixture says: the pack keeps the reply after the
    lane split its leading reasoning off, behind a prompt whose template had opened ``<think>``."""
    message = FIRST_HOUR["replies"][key]["message"]
    return message["reasoning_content"] + "\n</think>\n\n" + message["content"]


@pytest.mark.parametrize("key,call", [
    ("c3-S3-read_file", ("read_file", {"path": "project-notes.md", "root": "user_files"})),
    ("c3-S4-final-write_file",
     ("write_file", {"path": "final-check.txt", "root": "user_files", "content": "ГОТОВО"})),
], ids=["S3-read_file", "S4-final-write_file"])
def test_the_first_hours_call_after_a_sentence_runs_and_the_sentence_stays_the_replys_words(tmp_path, monkeypatch, key,
                                                                                             call):
    """The two first-hour replies the person got as raw ``<tool_call>`` text (c3 S3 and S4-final): a sentence, then the
    call on its own line. Through the lane behind the stand's template, as Main's work at medium: the call runs, the
    sentence is the reply's words and the reasoning stays the reasoning, neither mixed into the other."""
    recorded = FIRST_HOUR["replies"][key]["message"]
    tools = [_tool("read_file", {"path": {"type": "string"}, "root": {"type": "string"}}),
             _tool("write_file", {key: {"type": "string"} for key in ("path", "root", "content")})]
    ask = _local_lane(tmp_path, monkeypatch, [_server_text(key)], template=QWEN_TEMPLATES["stand-qwen3.5-9b"])
    message, payload = ask([{"role": "user", "content": "go"}], tools)
    assert payload["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert _calls(message) == [call] and message["tool_calls"][0]["id"] == "call_local_0"
    assert message["content"] == recorded["content"][:recorded["content"].index("\n\n<tool_call>")]
    assert message["reasoning"] == recorded["reasoning_content"] and "</think>" not in message["content"]


_X = ("read_file", {"path": "/x"})
_AS_TEXT = None  # the reply stays its text, as it came
RAW_TEXT_BOUNDARIES = [
    ("Let me check.\n" + _READ_FILE_XML, ("Let me check.", [_X])),
    ("   " + _READ_FILE_XML, (None, [_X])),
    # An inline <tool_call> before the real call is the words' own: no line break is made up before it.
    ("I write a <tool_call> block.\n" + _READ_FILE_XML, ("I write a <tool_call> block.", [_X])),
    ("<think>plan</think>I write a <tool_call> block.\n" + _READ_FILE_XML, ("I write a <tool_call> block.", [_X])),
    ("See " + _READ_FILE_XML, _AS_TEXT),
    ("<think>plan</think>See " + _READ_FILE_XML, _AS_TEXT),
    # Indented as Markdown code, at the reply's start and right after a closed thought, as written.
    ("    " + _READ_FILE_XML, _AS_TEXT),
    ("\t" + _READ_FILE_XML, _AS_TEXT),
    ("Plan.\n</think>\n    " + _READ_FILE_XML, _AS_TEXT),
    ("<think>plan</think>\n\t" + _READ_FILE_XML, _AS_TEXT),
    ("<think>plan</think>    " + _READ_FILE_XML, _AS_TEXT),
    # A thought opened and never closed holds what follows.
    ("<think>planning\n" + _READ_FILE_XML, _AS_TEXT),
    ("<reasoning>planning\n" + _READ_FILE_XML, _AS_TEXT),
    # Fences, closed or still open, a blockquote and inline code hold examples; a closed fence before a call is words.
    ("```\n" + _READ_FILE_XML + "\n```", _AS_TEXT),
    ("Example:\n```xml\n" + _READ_FILE_XML, _AS_TEXT),
    ("~~~\n" + _READ_FILE_XML + "\n~~~", _AS_TEXT),
    ("Plan:\n```\nstep one\n```\n" + _READ_FILE_XML, ("Plan:\n```\nstep one\n```", [_X])),
    ("> " + _READ_FILE_XML, _AS_TEXT),
    ("Example:\n> " + _READ_FILE_XML + "\n" + _READ_FILE_XML, ("Example:\n> " + _READ_FILE_XML, [_X])),
    ("`" + _READ_FILE_XML + "`", _AS_TEXT),
    # After the first call: whitespace only; a later call on a new line indented as code makes the whole reply text.
    ("Let me check.\n" + _READ_FILE_XML + " done", _AS_TEXT),
    (_READ_FILE_XML + "\nAnd then:\n" + _READ_FILE_XML, _AS_TEXT),
    (_READ_FILE_XML + "\n\n    " + _READ_FILE_XML, _AS_TEXT),
    (_READ_FILE_XML + "\n   " + _READ_FILE_XML, (None, [_X, _X])),
    (_READ_FILE_XML + "    " + _READ_FILE_XML, (None, [_X, _X])),
    ("Writing:\n" + json.dumps({"name": "read_file", "arguments": {"path": "</tool_call>"}}).join(
        ["<tool_call>", "</tool_call>"]), ("Writing:", [("read_file", {"path": "</tool_call>"})])),
]


@pytest.mark.parametrize("reply,read", RAW_TEXT_BOUNDARIES, ids=[f"reply-{i}" for i in range(len(RAW_TEXT_BOUNDARIES))])
def test_a_call_runs_only_where_the_raw_reply_opens_a_line_with_it_outside_code(reply, read):
    """Review nv-r13 §1 and §4: the reader finds a call on the reply as written after its reasoning, never on a
    trimmed or rejoined copy: a call opens a line outside Markdown code and quotes, outside a thought still open, and
    only whole calls follow it to the end; the words before it stay the reply's content."""
    from ouroboros.llm import LLMClient

    msg = {"role": "assistant", "content": reply, "tool_calls": []}
    parsed = LLMClient._parse_tool_calls_from_content(msg, {"read_file"})
    if read is _AS_TEXT:
        assert parsed is msg
    else:
        assert (parsed["content"], _calls(parsed)) == read


_Q = ("get_time", {})
_THOUGHT_SHUT = "A call looks like this:\n" + QCALL
_XML_THINK_ARG = ("<tool_call>\n<function=write_file>\n<parameter=content>\nline one\n</think>\nline two\n</parameter>\n"
                  "</function>\n</tool_call>")
_NOTE_THINK_ARG = "<tool_call>\n<function=note>\n<parameter=text>\n</think>\n</parameter>\n</function>\n</tool_call>"
_FENCES = (("tilde", "~~~"), ("backtick", "```"))
_NOTE_JSON = '<tool_call>{"name":"note","arguments":{}}</tool_call>'
_MARKER_WORDS = "<tool_call> is an XML tag."
_UNFINISHED = "<tool_call>\n<function=get_time>\n<parameter=x>\nhm\n"
_REAL_XML = ("<tool_call>\n<function=write_file>\n<parameter=path>\nnotes.md\n</parameter>\n<parameter=content>\nhello\n"
             "</parameter>\n</function>\n</tool_call>")
_REAL = ("write_file", {"path": "notes.md", "content": "hello"})
_MARKER_ARG = ("<tool_call>\n<function=write_file>\n<parameter=path>\ndoc.md\n</parameter>\n<parameter=content>\nThe tag\n"
               "<tool_call>\nopens a call.\n</parameter>\n</function>\n</tool_call>")
_MARKER_ARG_READ = ("write_file", {"path": "doc.md", "content": "The tag\n<tool_call>\nopens a call."})
# reply, then (content, reasoning, calls) where the template opened the reply's thought, and with no count of that
# (None where they are the same); _AS_TEXT: the reply stays its text.
THOUGHT_AND_CODE = {
    # Review nv-r16, Neon: only whole calls, first character to last, are calls though the thought never closes.
    "only-a-call": (QCALL, (None, "", [_Q]), None),
    "only-two-calls": ("\n" + QCALL + "\n" + QCALL + "\n", (None, "", [_Q, _Q]), None),
    "only-a-call-holding-a-closing-line": (
        _XML_THINK_ARG, (None, "", [("write_file", {"content": "line one\n</think>\nline two"})]), None),
    "words-then-a-call": ("Let me check.\n" + QCALL, _AS_TEXT, ("Let me check.", "", [_Q])),
    "a-call-then-words": (QCALL + "\nDone.", _AS_TEXT, _AS_TEXT),
    "only-a-call-indented-as-code": ("    " + QCALL, _AS_TEXT, _AS_TEXT),
    # Review nv-r16, Astra 1: the closing line is found on the raw reply, Markdown code stepped over to its end.
    "closing-line-in-an-open-tilde-fence": ("Example:\n~~~xml\n</think>\n" + _THOUGHT_SHUT, _AS_TEXT, _AS_TEXT),
    "closing-line-in-an-open-backtick-fence": ("Example:\n```\n</think>\n" + _THOUGHT_SHUT, _AS_TEXT, _AS_TEXT),
    "closing-line-in-a-closed-fence-then-a-real-one": (
        "Plan.\n~~~xml\n</think>\n~~~\n</think>\nI will check.\n" + QCALL,
        ("I will check.", "Plan.\n~~~xml\n</think>\n~~~", [_Q]), None),
    "closing-line-indented-four-spaces": (
        "Example:\n\n    </think>\n" + _THOUGHT_SHUT, _AS_TEXT, ("Example:\n\n    </think>\nA call looks like this:", "", [_Q])),
    "closing-line-indented-by-a-tab": (
        "Example:\n\n\t</think>\n" + _THOUGHT_SHUT, _AS_TEXT, ("Example:\n\n\t</think>\nA call looks like this:", "", [_Q])),
    "closing-line-indented-three-spaces": ("Plan.\n   </think>\n" + QCALL, (None, "Plan.", [_Q]), None),
    "thought-that-starts-with-the-marker": (
        "<tool_call> is an XML tag.\n</think>\n" + QCALL, (None, "<tool_call> is an XML tag.", [_Q]), None),
    "thought-that-is-a-whole-call": (QCALL + "\n</think>\n\n" + QCALL, (None, QCALL, [_Q]), None),
    "own-thought-quoting-its-closing-tag": (
        "<think>The tag `</think>` ends a thought.</think>\n" + QCALL,
        (None, "The tag `</think>` ends a thought.", [_Q]), None),
    # Review nv-r16, Astra 4: a tag in Markdown code after the thought is the reply's own text.
    "an-opener-in-inline-code": ("Plan.\n</think>\nThe tag `<think>` opens a thought.\n" + QCALL,
                                 ("The tag `<think>` opens a thought.", "Plan.", [_Q]), None),
    "a-pair-in-inline-code": ("Plan.\n</think>\nLiteral `<think>x</think>`.\n" + QCALL,
                              ("Literal `<think>x</think>`.", "Plan.", [_Q]), None),
    "a-pair-in-a-fence": ("Plan.\n</think>\n```\n<reasoning>x</reasoning>\n```\n" + QCALL,
                          ("```\n<reasoning>x</reasoning>\n```", "Plan.", [_Q]), None),
    "an-opener-on-a-code-line": ("Plan.\n</think>\nAs code:\n\n    <think>\n\n" + QCALL,
                                 ("As code:\n\n    <think>", "Plan.", [_Q]), None),
    "an-opener-in-the-words": ("Plan.\n</think>\nThe tag <think> opens a thought.\n" + QCALL, _AS_TEXT, _AS_TEXT),
    "a-pair-in-the-words": ("Plan.\n</think>\nSo <think>x</think> it is.\n" + QCALL,
                            ("So  it is.", "Plan.\n\nx", [_Q]), None),
    # Review nv-r17, Astra 1: whole calls, one of a tool the request does not offer: all of it is text, and the
    # closing line in that call's argument starts no second reading.
    "a-refused-call-holding-a-closing-line-then-a-call": (_NOTE_THINK_ARG + "\n" + QCALL, _AS_TEXT, _AS_TEXT),
    "a-refused-call-then-a-call": (_NOTE_THINK_ARG.replace("</think>", "Example") + "\n" + QCALL, _AS_TEXT, _AS_TEXT),
    # Astra 2: a fence's marker stands behind at most three spaces; behind a tab or four it is a code line.
    **{f"{name}-marker-after-{gap_name}-opens-no-fence": (
        f"Markdown example:\n\n{gap}{marker}xml\n\n</think>\n" + QCALL,
        (None, f"Markdown example:\n\n{gap}{marker}xml", [_Q]), None)
       for name, marker in _FENCES for gap_name, gap in (("a-tab", "\t"), ("four-spaces", "    "))},
    **{f"{name}-marker-after-{gap_name}-closes-no-fence": (
        f"Markdown example:\n{marker}xml\n{gap}{marker}\n</think>\nThe example is:\n" + QCALL, _AS_TEXT, _AS_TEXT)
       for name, marker in _FENCES for gap_name, gap in (("a-tab", "\t"), ("four-spaces", "    "))},
    **{f"{name}-marker-after-three-spaces-closes-its-fence": (
        f"Markdown example:\n{marker}xml\n   {marker}\n</think>\nThe example is:\n" + QCALL,
        ("The example is:", f"Markdown example:\n{marker}xml\n   {marker}", [_Q]), None) for name, marker in _FENCES},
    "backticks-with-a-backtick-after-them-open-no-fence": (
        "Plan: ```x``` then.\n```x``` is inline.\n</think>\n" + QCALL,
        (None, "Plan: ```x``` then.\n```x``` is inline.", [_Q]), None),
    # Astra 3: only the reply's first visible character, outside code, opens a thought of its own.
    "own-opening-tag-indented-four-spaces": (
        "    <think>\nThe example ends with </think> here.\n" + QCALL, _AS_TEXT,
        ("<think>\nThe example ends with </think> here.", "", [_Q])),
    "own-opening-tag-indented-by-a-tab": (
        "\t<think>\nThe example ends with </think> here.\n" + QCALL, _AS_TEXT,
        ("<think>\nThe example ends with </think> here.", "", [_Q])),
    "own-opening-tag-indented-then-a-closing-line": (
        "    <think>\nAn example.\n</think>\n" + QCALL, (None, "<think>\nAn example.", [_Q]), None),
    "own-opening-tag-indented-three-spaces": (
        "   <think>\nIt ends with </think> here.\n" + QCALL, ("here.", "It ends with", [_Q]), None),
    # Astra 4: inline code runs between matching backticks across the lines of its paragraph, as the chat shows it.
    "a-closing-line-in-inline-code-across-lines": (
        "The notation is `start\n</think>\nend`.\nExample:\n" + QCALL, _AS_TEXT,
        ("The notation is `start\n</think>\nend`.\nExample:", "", [_Q])),
    "an-opener-in-inline-code-across-lines": (
        "Plan.\n</think>\nThe notation is `start\n<think>\nend`.\n" + QCALL,
        ("The notation is `start\n<think>\nend`.", "Plan.", [_Q]), None),
    "a-pair-in-inline-code-across-lines": (
        "Plan.\n</think>\nThe notation is `start\n<think>x</think>\nend`.\n" + QCALL,
        ("The notation is `start\n<think>x</think>\nend`.", "Plan.", [_Q]), None),
    "a-blank-line-ends-the-paragraph-of-a-lone-backtick": (
        "A lone ` tick.\n\n</think>\nThe ` tick.\n" + QCALL, ("The ` tick.", "A lone ` tick.", [_Q]), None),
    # Astra 5 (#4846): a tag's kind is what the pattern matched; U+017F reads as s under IGNORECASE, as on the target.
    "a-reasoning-block-closed-with-a-long-s": (
        "<reasoning>plan</rea\u017foning>\n" + QCALL, _AS_TEXT, (None, "plan", [_Q])),
    "a-reasoning-block-opened-with-a-long-s": (
        "<rea\u017foning>plan</reasoning>\n" + QCALL, _AS_TEXT, (None, "plan", [_Q])),
    "a-think-block-closed-as-reasoning": ("<think>plan</reasoning>\n" + QCALL, _AS_TEXT, _AS_TEXT),
    # Review nv-r18, Astra 4: the whole package a reply ends with after words is calls too, and a closing line in its
    # arguments ends no thought: an open thought stays open (no call), and with no thought the package is read as it
    # stands, refused whole where one name is.
    "words-then-a-refused-call-holding-a-closing-line-then-a-call": (
        "Let me check.\n" + _NOTE_THINK_ARG + "\n" + QCALL, _AS_TEXT, _AS_TEXT),
    "words-then-a-refused-call-then-a-call": (
        "Let me check.\n" + _NOTE_THINK_ARG.replace("</think>", "example") + "\n" + QCALL, _AS_TEXT, _AS_TEXT),
    "a-closing-line-then-words-and-a-refused-call-holding-one": (
        "Real plan.\n</think>\nLet me check.\n" + _NOTE_THINK_ARG + "\n" + QCALL, _AS_TEXT, _AS_TEXT),
    "words-then-an-allowed-call-holding-a-closing-line": (
        "Let me check.\n" + _XML_THINK_ARG, _AS_TEXT,
        ("Let me check.", "", [("write_file", {"content": "line one\n</think>\nline two"})])),
    "a-closing-line-then-words-and-an-allowed-call-holding-one": (
        "Plan.\n</think>\nLet me check.\n" + _XML_THINK_ARG,
        ("Let me check.", "Plan.", [("write_file", {"content": "line one\n</think>\nline two"})]), None),
    "marker-words-then-a-refused-call-holding-a-closing-line-then-a-call": (
        _MARKER_WORDS + "\nLet me check.\n" + _NOTE_THINK_ARG + "\n" + QCALL, _AS_TEXT, _AS_TEXT),
    "words-then-a-refused-call-holding-a-marker-line-and-a-closing-line-then-a-call": (
        "Let me check.\n" + _NOTE_THINK_ARG.replace("</think>", "<tool_call>\n</think>") + "\n" + QCALL, _AS_TEXT, _AS_TEXT),
    "an-example-call-in-the-thought-then-words-and-a-call": (
        "An example:\n" + QCALL + "\n</think>\nLet me check.\n" + QCALL,
        ("Let me check.", "An example:\n" + QCALL, [_Q]), None),
    # Fix round 3b: a block the thought left unfinished swallows the thought's closing tag and the real call after it;
    # a ``<tool_call>`` opening a line between the tag and that block's end says so, and the tag closes the thought.
    "an-unfinished-xml-block-in-the-thought-then-the-real-call": (
        "I might write\n" + _UNFINISHED + "</think>\n" + _REAL_XML,
        (None, "I might write\n" + _UNFINISHED.strip(), [_REAL]), None),
    "an-unfinished-xml-block-in-the-thought-then-a-blank-line-and-the-real-call": (
        "I might write\n" + _UNFINISHED + "</think>\n\n" + _REAL_XML,
        (None, "I might write\n" + _UNFINISHED.strip(), [_REAL]), None),
    "an-unfinished-xml-block-in-the-replys-own-thought-then-the-real-call": (
        "<think>Plan.\n" + _UNFINISHED + "</think>\n" + _REAL_XML, (None, "Plan.\n" + _UNFINISHED.strip(), [_REAL]), None),
    # Review nv-r19, Astra 1: the real call may share its line with a reasoning wrapper, which the reader takes away
    # before it looks for the call line; the check reads the stretch after the tag the same way.
    **{f"an-unfinished-xml-block-in-the-thought-then-{name}-and-the-real-call-on-one-line": (
        "I might write\n" + _UNFINISHED + "</think>\n" + wrapper + _REAL_XML,
        (None, "\n\n".join(("I might write\n" + _UNFINISHED.strip(), *inner)), [_REAL]), None)
       for name, wrapper, inner in (("an-empty-think-pair", "<think></think>", ()),
                                    ("a-think-pair", "<think>Ready.</think>", ("Ready.",)),
                                    ("a-reasoning-pair", "<reasoning>Ready.</reasoning>", ("Ready.",)),
                                    ("a-think-pair-on-the-line-before", "<think>Ready.</think>\n", ("Ready.",)))},
    "an-unfinished-xml-block-in-the-replys-own-thought-then-a-think-pair-and-the-real-call-on-one-line": (
        "<think>I might write\n" + _UNFINISHED + "</think>\n<think>Ready.</think>" + _REAL_XML,
        (None, "I might write\n" + _UNFINISHED.strip() + "\n\nReady.", [_REAL]), None),
    "a-closing-line-then-a-think-pair-and-the-real-call-on-one-line": (
        "I might write\n</think>\n<think>Ready.</think>" + _REAL_XML, (None, "I might write\n\nReady.", [_REAL]), None),
    # Pinned as they are (known limit): with no words before it the unfinished block is the reply's first call.
    "only-an-unfinished-xml-block-swallowing-the-real-call": (
        _UNFINISHED + "</think>\n" + _REAL_XML,
        (None, "", [("get_time", {"x": "hm\n</think>\n<tool_call>\n<function=write_file>\n<parameter=path>\nnotes.md",
                                  "content": "hello"})]), None),
    # Known limit: marker words before the package and a marker line in the refused argument escape both readings.
    "marker-words-then-a-refused-call-holding-a-marker-line-and-a-closing-line-then-a-call": (
        _MARKER_WORDS + "\nLet me check.\n" + _NOTE_THINK_ARG.replace("</think>", "<tool_call>\n</think>") + "\n" + QCALL,
        ("</parameter>\n</function>\n</tool_call>",
         _MARKER_WORDS + "\nLet me check.\n<tool_call>\n<function=note>\n<parameter=text>\n<tool_call>", [_Q]), None),
    # An argument holding a line that opens with the marker stays the argument (no closing tag is in play).
    "only-a-call-holding-a-marker-line": (_MARKER_ARG, (None, "", [_MARKER_ARG_READ]), None),
    "words-then-a-call-holding-a-marker-line": (
        "Writing it.\n" + _MARKER_ARG, _AS_TEXT, ("Writing it.", "", [_MARKER_ARG_READ])),
    "a-closing-line-then-a-call-holding-a-marker-line": (
        "Plan.\n</think>\n\n" + _MARKER_ARG, (None, "Plan.", [_MARKER_ARG_READ]), None),
    # Review nv-r18, Astra 5: a refusal is final only for a whole package, every block of it parsing; marker words
    # after a refused example make the text no package, so the thought's real closing line is found.
    "a-refused-call-then-marker-words-then-the-closing-line": (
        _NOTE_JSON + "\n" + _MARKER_WORDS + "\n</think>\n" + QCALL, (None, _NOTE_JSON + "\n" + _MARKER_WORDS, [_Q]), None),
    "a-nameless-call-then-marker-words-then-the-closing-line": (
        '<tool_call>{"arguments":{}}</tool_call>\n' + _MARKER_WORDS + "\n</think>\n" + QCALL,
        (None, '<tool_call>{"arguments":{}}</tool_call>\n' + _MARKER_WORDS, [_Q]), None),
    "an-allowed-call-then-marker-words-then-the-closing-line": (
        QCALL + "\n" + _MARKER_WORDS + "\n</think>\n" + QCALL, (None, QCALL + "\n" + _MARKER_WORDS, [_Q]), None),
    "a-refused-call-then-ordinary-words-then-the-closing-line": (
        _NOTE_JSON + "\nThis is just an example.\n</think>\n" + QCALL,
        (None, _NOTE_JSON + "\nThis is just an example.", [_Q]), None),
    "a-refused-call-then-the-closing-line": (_NOTE_JSON + "\n</think>\n" + QCALL, (None, _NOTE_JSON, [_Q]), None),
    "a-refused-call-then-a-call-is-a-whole-package": (_NOTE_JSON + "\n" + QCALL, _AS_TEXT, _AS_TEXT),
    # Review nv-r18, Astra 6: lines end as the chat's do, at "\r\n", a lone "\r" and "\n" and nowhere else, and only
    # spaces and tabs indent a line as code: U+00A0 is the line's text (Marked lexes a paragraph).
    **{f"only-a-call-after-{name}-is-a-code-line": (gap + QCALL, _AS_TEXT, _AS_TEXT) for name, gap in (
        ("cr-four", "\r    "), ("cr-tab", "\r\t"), ("crlf-four", "\r\n    "), ("lf-four", "\n    "))},
    **{f"only-a-call-after-{name}": (gap + QCALL, (None, "", [_Q]), None) for name, gap in (
        ("cr-three", "\r   "), ("nbsp-tab", "\u00a0\t"), ("nbsp-then-four-spaces", "\u00a0    "),
        ("a-line-separator-and-four-spaces", "\u2028    "), ("a-form-feed-and-four-spaces", "\x0c    "))},
    **{f"a-closing-line-ending-with-{name}": ("Plan." + end + "</think>" + end + QCALL, (None, "Plan.", [_Q]), None)
       for name, end in (("a-lone-cr", "\r"), ("crlf", "\r\n"))},
    "a-closing-tag-before-a-line-separator-is-not-alone-on-its-line": (
        "Plan.\n</think>\u2028" + QCALL, _AS_TEXT, _AS_TEXT),
    "a-fence-closed-on-a-cr-line-then-a-real-closing-line": (
        "Plan.\r~~~xml\r</think>\r~~~\r</think>\rI will check.\r" + QCALL,
        ("I will check.", "Plan.\r~~~xml\r</think>\r~~~", [_Q]), None),
    "a-closing-line-on-a-cr-code-line": (
        "Example:\r\r    </think>\r" + _THOUGHT_SHUT, _AS_TEXT, ("Example:\r\r    </think>\rA call looks like this:", "", [_Q])),
    **{f"a-second-call-after-{name}-keeps-all-text": (QCALL + gap + QCALL, _AS_TEXT, _AS_TEXT) for name, gap in (
        ("cr-four", "\r    "), ("crlf-tab", "\r\n\t"))},
    **{f"a-second-call-after-{name}": (QCALL + gap + QCALL, (None, "", [_Q, _Q]), None) for name, gap in (
        ("cr-three", "\r   "), ("a-line-of-nbsp-then-four-spaces", "\n\u00a0    "))},
}


@pytest.mark.parametrize("opened", [True, None], ids=["thought-opened", "no-count"])
@pytest.mark.parametrize("case", sorted(THOUGHT_AND_CODE))
def test_a_replys_thought_ends_and_its_tags_count_only_outside_markdown_code(case, opened):
    """Review nv-r16. The call reader on the raw reply: where its thought ends (``llm_local.leading_thought``), which
    think/reasoning tags are the model's and which are the reply's own text in Markdown code, and the one reply read as
    calls though the template's thought never closed: nothing but whole calls."""
    from ouroboros.llm import LLMClient

    reply, behind_a_thought, uncounted = THOUGHT_AND_CODE[case]
    read = behind_a_thought if opened or uncounted is None else uncounted
    msg = {"role": "assistant", "content": reply, "tool_calls": []}
    parsed = LLMClient._parse_tool_calls_from_content(msg, {"get_time", "write_file"}, think_opened=opened)
    if read is _AS_TEXT:
        assert parsed is msg
    else:
        assert (parsed["content"], parsed.get("reasoning", ""), _calls(parsed)) == read


def _xml_call(name, args):
    params = "\n".join(f"<parameter={key}>\n{value}\n</parameter>" for key, value in args.items())
    return f"<tool_call>\n<function={name}>\n{params}\n</function>\n</tool_call>"


@pytest.mark.parametrize("opened", [True, False, None], ids=["thought-opened", "no-thought", "no-count"])
@pytest.mark.parametrize("batch", ["", "\n" + QCALL], ids=["alone", "then-a-call"])
@pytest.mark.parametrize("case", ["a-write-holding-a-closing-line-and-a-wrapped-marker-line",
                                  "a-call-holding-a-marker-spelled-around-a-wrapper"])
def test_an_argument_after_words_keeps_its_closing_line_and_no_marker_is_assembled(case, batch, opened):
    """Review nv-r20, Astra. After words, a call whose argument holds a closing line is that call: the tag closes no
    thought where the reply after it would read as no calls, and a marker spelled in pieces around a reasoning
    wrapper is no call opening, so no call is assembled from it. Behind a thought the template opened and that never
    closes, all of it stays thought."""
    from ouroboros.llm import LLMClient

    words, name, args = {
        "a-write-holding-a-closing-line-and-a-wrapped-marker-line": (
            "Writing it.\n", "write_file", {"path": "notes.md", "content": "</think>\n<think></think><tool_call>"}),
        "a-call-holding-a-marker-spelled-around-a-wrapper": (
            "Here is the sample.\n", "format_text",
            {"text": "</think>\nThis is the spelling.\n<tool_<reasoning>aside</reasoning>call>\n"
                     "<function=format_text>\n<parameter=text>\nsample"}),
    }[case]
    msg = {"role": "assistant", "content": words + _xml_call(name, args) + batch, "tool_calls": []}
    parsed = LLMClient._parse_tool_calls_from_content(msg, {name, "get_time"}, think_opened=opened)
    if opened:
        assert parsed is msg
    else:
        assert (parsed["content"], _calls(parsed)) == (words.strip(), [(name, args)] + ([_Q] if batch else []))


class _CountedLineEnds:
    """The readers' line model (``local_reply_grammar.LINE_END``), counting the characters its searches cover."""

    def __init__(self, pattern):
        self.pattern, self.covered = pattern, 0

    def search(self, text, start=0, end=sys.maxsize):
        found = self.pattern.search(text, start, end)
        self.covered += (found.end() if found else min(end, len(text))) - start
        return found

    def finditer(self, text):
        self.covered += len(text)
        return self.pattern.finditer(text)


class _CountedText(str):
    """A text that counts the characters its searches for a line break cover."""

    covered = 0

    def find(self, word, start=0, end=None):
        end = len(self) if end is None else end
        at = super().find(word, start, end)
        if word == "\n":
            self.covered += (end if at < 0 else at + 1) - start
        return at

    def rfind(self, word, start=0, end=None):
        end = len(self) if end is None else end
        at = super().rfind(word, start, end)
        if word == "\n":
            self.covered += end - (start if at < 0 else at)
        return at


@pytest.mark.parametrize("tag", ["</think>", "<tool_call>"])
def test_a_line_of_many_tags_has_its_ends_found_once(monkeypatch, tag):
    """Review nv-r17, Astra 6 (the decision's O(n)): one line holding a tag a thousand times is searched for its ends
    once, not once per tag (it covered 15.7 million characters for 15 thousand), by the thought's reader and by the
    call line's. The line model's own searches are the ones counted (review nv-r18, 6): one pass for the code, one for
    the lines of the tags."""
    from ouroboros import llm_local
    from ouroboros.llm import _first_call_line
    from ouroboros.llm_local import leading_thought

    for read, miss, own in ((leading_thought, None, "</think>"), (_first_call_line, -1, "<tool_call>")):
        line = _CountedText((f"quote {tag} " * 1024) + "\nmore")
        ends = _CountedLineEnds(llm_local.LINE_END)
        monkeypatch.setattr(llm_local, "LINE_END", ends)
        assert read(line) == miss
        covered = line.covered + ends.covered  # a reader that meets its own tag does search: the count is live
        assert (len(line) if tag == own else 0) <= covered <= 2 * len(line), (read.__name__, covered, len(line))


def test_an_example_call_in_a_fence_the_thought_never_closed_reaches_no_registry(tmp_path, monkeypatch):
    """Review nv-r16, Astra 1, through the lane behind the stand's template at medium: the thought holds an unclosed
    ``~~~xml`` block whose example has a ``</think>`` line and a call. It is no call (it ran one round; on the target
    it was text): the reply's text, read as an answer is read."""
    reply = "Example:\n~~~xml\n</think>\nA call looks like this:\n" + _READ_FILE_XML
    ask = _local_lane(tmp_path, monkeypatch, [reply], template=QWEN_TEMPLATES["stand-qwen3.5-9b"])
    message, _payload = ask([{"role": "user", "content": "Show a call."}], [_tool("read_file", {"path": {"type": "string"}})])
    assert ask.counted and _shown(message) == ("A call looks like this:\n" + _READ_FILE_XML, "Example:\n~~~xml", [])


def test_the_count_says_whether_the_template_opened_the_replys_thought(monkeypatch):
    """Review nv-r15 (Astra): the owned server's count reports whether the rendered prompt ends with ``<think>`` opened,
    from the very render generation uses. The stand's Qwen3.5-9B template opens it unless told not to; the shipped
    9B preset's opens it only when told to; Gemma 4's thought and another model's prompt are no ``<think>``."""
    messages = [{"role": "user", "content": "What time is it?"}]
    for template, by_switch in ((QWEN_TEMPLATES["stand-qwen3.5-9b"], {None: True, True: True, False: False}),
                                (QWEN_TEMPLATES["qwen35-9b"], {None: False, True: True, False: False}),
                                (GEMMA4_TEMPLATE, {None: False, True: False, False: False}),
                                (FIXTURES / "llama-cpp-qwen2.5-7b-instruct-chat-template.jinja",
                                 {None: False, True: False, False: False})):
        for switch, opened in by_switch.items():
            assert _counted(monkeypatch, template, messages, switch)["think_opened"] is opened, (template.name, switch)


@pytest.mark.parametrize("template,read", [
    ("stand-qwen3.5-9b", ("Let me check.\n" + _READ_FILE_XML, "", [])),
    ("qwen35-9b", ("Let me check.", "", [("read_file", {"path": "/x"})])),
], ids=["thought-left-open", "thought-closed-by-the-template"])
def test_one_reply_reads_by_whether_its_template_left_the_thought_open(tmp_path, monkeypatch, template, read):
    """Review nv-r15 (Astra's blocker): the same reply, words and then a call with no ``</think>``, behind the two 9B
    templates at their own defaults (a service call that sends no switch). Behind the stand's, which opened the
    thought, all of it is still thought: text. Behind the preset's, which wrote the thought closed, the call runs and
    the words stay its content."""
    ask = _local_lane(tmp_path, monkeypatch, ["Let me check.\n" + _READ_FILE_XML], template=QWEN_TEMPLATES[template])
    message, payload = ask([{"role": "user", "content": "Read /x."}], [_tool("read_file", {"path": {"type": "string"}})],
                           model_role="")
    assert "extra_body" not in payload and ask.counted[-1]["messages"] == payload["messages"]
    assert _shown(message) == read


@contextlib.contextmanager
def _text_loop(tmp_path, monkeypatch, constraint=None):
    """A real registry bound as the text loop binds it (``bind_resident_schemas`` with ``gateway=True``) inside a task's
    model wait whose tool context is the registry's own, so the resident Nano schemas come out marked as that loop's
    selection. ``(registry, resident, run)``: ``run(call)`` dispatches one read call as the loop does
    (``resolve_gateway_call``, ``_execute_single_tool``), after the wait (a bare test task has no pause authority to
    read); Safety's model is not asked. With ``constraint`` the actor is a delegated subagent under it."""
    import queue

    import ouroboros.safety as safety
    from ouroboros.loop_tool_execution import _execute_single_tool
    from ouroboros.model_wait import current_model_wait, task_model_wait_scope
    from ouroboros.owner_wait import direct_owner_wait
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from ouroboros.tools.tool_discovery import bind_resident_schemas, resolve_gateway_call

    monkeypatch.setattr(safety, "check_safety", lambda *_args, **_kwargs: (True, ""))
    repo, logs = tmp_path / "repo", tmp_path / "logs"
    repo.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path, task_id="root-task", is_direct_chat=True, current_chat_id=1,
                      event_queue=queue.Queue())
    ctx.owner_wait_callback = direct_owner_wait
    if constraint is not None:
        ctx.is_direct_chat, ctx.task_contract, ctx.task_constraint = False, {"delegation_role": "subagent"}, constraint
    registry = ToolRegistry(repo_dir=repo, drive_root=tmp_path)
    registry.set_context(ctx)
    with task_model_wait_scope(task={"id": "root-task"}, drive_root=tmp_path, event_queue=None, worker_slot_held=False):
        current_model_wait().tool_context = ctx
        resident = initial_tool_schemas(registry, context_mode="nano")
        bind_resident_schemas(registry, resident, gateway=True)

        def run(call):
            return _execute_single_tool(registry, resolve_gateway_call(call, tools=registry), logs,
                                        "root-task")["tool_result"]

        yield registry, resident, run


_S5_OBJECTIVE = ("Прочитать файл project-notes.md из моих файлов и записать его краткое содержание (10–15 строк) в "
                 "файл summary.md там же.")
_S5_CALL = ("start_task", {"objective": _S5_OBJECTIVE, "allowed_resources": {"user_files": "read, write"},
                           "memory_mode": "low"})
_ASK_S5 = [{"role": "user", "content": "Запусти фоновую работу: прочитай project-notes.md и запиши summary.md."}]


def test_the_first_hours_background_start_is_read_in_the_text_loop_and_its_registry_answers_it(tmp_path, monkeypatch):
    """c4 S5 (Nano): asked to start background work, the model called ``start_task``, which Nano keeps out of its
    standing schemas but its catalog can call (``call_tool``), and the request's name filter made the call the person's
    text. In the text loop's own request the call is read (review nv-r13 §2) and the registry answers it as it answers
    any call: these arguments are not ``start_task``'s, so the next round gets a typed argument error with the tool's
    schema, and nothing is scheduled."""
    with _text_loop(tmp_path, monkeypatch) as (_registry, resident, run):
        assert "start_task" not in {row["function"]["name"] for row in resident}
        ask = _local_lane(tmp_path, monkeypatch, [_server_text("c4-S5-start_task")])
        message, payload = ask(_ASK_S5, resident)
        assert [row["function"]["name"] for row in payload["tools"]] == [row["function"]["name"] for row in resident]
        assert _calls(message) == [_S5_CALL] and message["content"] is None
        assert message["reasoning"] == FIRST_HOUR["replies"]["c4-S5-start_task"]["message"]["reasoning_content"]
    result = run(message["tool_calls"][0])
    assert result.code == "TOOL_ARG_ERROR" and "unsupported argument(s): allowed_resources, memory_mode" in result.text
    assert "\n## start_task\n" in result.text  # the tool's schema for the corrected call (``with_gateway_schema``)


def test_a_cold_calls_values_take_the_types_its_catalog_schema_declares(tmp_path, monkeypatch):
    """A call of a tool outside the request's schemas has its XML values typed by the catalog's schema for it: ``mine``
    is ``start_task``'s boolean. Without that schema the value stays the text the model wrote, which the tool refuses."""
    from ouroboros.llm import LLMClient

    reply = ("<tool_call>\n<function=start_task>\n<parameter=objective>\nSummarize the notes.\n</parameter>\n"
             "<parameter=mine>\ntrue\n</parameter>\n</function>\n</tool_call>")
    with _text_loop(tmp_path, monkeypatch) as (_registry, resident, _run):
        message, _payload = _local_lane(tmp_path, monkeypatch, [reply])(_ASK_S5, resident)
    assert _calls(message) == [("start_task", {"objective": "Summarize the notes.", "mine": True})]
    assert _calls(LLMClient._parse_tool_calls_from_content({"content": reply})) == [
        ("start_task", {"objective": "Summarize the notes.", "mine": "true"})]


_WRITE_FILE_XML = ("<tool_call>\n<function=write_file>\n<parameter=path>\nx.txt\n</parameter>\n<parameter=content>\nhi\n"
                   "</parameter>\n</function>\n</tool_call>")
_READONLY_CHILD = {"mode": "local_readonly_subagent"}


@pytest.mark.parametrize("reply,disabled,constraint,answer", [
    ("<tool_call>\n<function=rm_rf>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>", [], None,
     ("error", "UNKNOWN_TOOL", "Nothing was executed")),
    (None, ["start_task"], None, ("blocked", "RESOURCE_CONSTRAINT_BLOCKED", "disabled_tools withholds 'start_task'")),
    (None, None, _READONLY_CHILD, ("blocked", "ACCESS_BLOCKED", "LOCAL_READONLY_SUBAGENT_BLOCKED")),
    (_WRITE_FILE_XML, None, _READONLY_CHILD, ("blocked", "ACCESS_BLOCKED", "LOCAL_READONLY_SUBAGENT_BLOCKED")),
], ids=["a-name-no-catalog-has", "a-tool-the-task-withholds", "a-readonly-subagents-start_task",
        "a-readonly-subagents-write_file"])
def test_a_call_read_in_the_text_loop_meets_the_registrys_own_gates(tmp_path, monkeypatch, reply, disabled,
                                                                    constraint, answer):
    """Reading any name in the text loop admits nothing by itself: a name outside the actor's catalog is unknown and
    nothing runs; a tool the task's contract withholds is blocked, as for a call the server returned; and a read-only
    subagent's recorded ``start_task`` or a ``write_file`` meets the subagent's own gate (review nv-r16): blocked,
    the tool's handler never entered, and its catalog gives the reader no schema for a tool it may not call."""
    from ouroboros.tools.tool_discovery import local_catalog_schema_lookup

    entered = []
    with _text_loop(tmp_path, monkeypatch, constraint) as (registry, resident, run):
        if disabled is not None:
            registry._ctx.task_contract = {"disabled_tools": disabled}
        for name in ("start_task", "write_file"):
            registry.override_handler(name, lambda *_args, _name=name, **_kwargs: entered.append(_name) or "ran")
        assert (local_catalog_schema_lookup(resident)("write_file") is None) is (constraint is not None)
        message, _payload = _local_lane(tmp_path, monkeypatch, [reply or _server_text("c4-S5-start_task")])(
            _ASK_S5, resident)
        [call] = message["tool_calls"]
    result = run(call)
    assert (result.status, result.code) == answer[:2] and answer[2] in result.text, result.text
    assert entered == [] and not (tmp_path / "repo" / "x.txt").exists()


def test_outside_the_text_loop_or_under_a_named_choice_only_the_requests_own_tools_are_read(tmp_path, monkeypatch):
    """A direct call (plain schema rows, no loop's marking) reads only the tools it declared, and a request naming one
    function reads only that one, in the text loop too; for either reader (Qwen's, Gemma 4's by its first marker)."""
    s5, gemma4 = _server_text("c4-S5-start_task"), f"<|tool_call>call:start_task{{objective:{Q}x{Q}}}<tool_call|>"
    named = {"type": "function", "function": {"name": "read_file"}}
    ask = _local_lane(tmp_path, monkeypatch, [s5, gemma4, s5, gemma4, gemma4])
    for reply in (s5, gemma4):
        direct, _payload = ask(_ASK_S5, [_tool("get_time"), _tool("read_file")])
        assert _calls(direct) == [], reply
    with _text_loop(tmp_path, monkeypatch) as (_registry, resident, _run):
        for _reply in (s5, gemma4):
            chosen, payload = ask(_ASK_S5, resident, tool_choice=named)
            assert payload["tool_choice"] == named and _calls(chosen) == []
        read, _payload = ask(_ASK_S5, resident)
    assert _calls(read) == [("start_task", {"objective": "x"})]


def test_behind_gemma4s_own_tail_the_text_loops_call_is_gemma4s_and_a_qwen_call_stays_text(tmp_path, monkeypatch):
    """With the text loop's catalog, behind a prompt its count says ended as Gemma 4's template ends one: a Gemma 4 call
    of a tool outside the standing schemas is read, and a Qwen call is still this reader's text, never the Qwen
    reader's (the isolation behind ``gemma4_tail`` stays)."""
    gemma4 = f"<|channel>thought\nStart it.<channel|><|tool_call>call:start_task{{objective:{Q}x{Q}}}<tool_call|>"
    with _text_loop(tmp_path, monkeypatch) as (_registry, resident, _run):
        ask = _local_lane(tmp_path, monkeypatch, [gemma4, _server_text("c4-S5-start_task")], template=GEMMA4_TEMPLATE)
        read, _payload = ask(_ASK_S5, resident)
        kept, _payload = ask(_ASK_S5, resident)
    assert _shown(read) == ("", "Start it.", [("start_task", {"objective": "x"})])
    assert _calls(kept) == [] and kept["content"] == _server_text("c4-S5-start_task")


def test_gemma4_reads_a_named_choice_strictly_and_a_later_call_indented_as_code_keeps_all_text():
    """Review nv-r15 #2 (Astra): a call after the first that starts a new line indented four spaces is a Markdown code
    example, so the whole batch stays text, even where any name may be read; two calls on one line, or a call on a
    new line not indented as code, still run. A request naming one function reads only that one (nv-r13 §1)."""
    second = f"<|tool_call>call:start_task{{objective:{Q}x{Q}}}<tool_call|>"
    first = "<|tool_call>call:list_files{}<tool_call|>"
    for gap, read in (("\n\n    ", None), ("\n\t", None), ("    ", 2), ("\n\n", 2), ("\n   ", 2),
                      ("\r    ", None), ("\r\n\t", None), ("\r   ", 2)):  # a lone "\r" ends a line too (nv-r18, 6)
        reply = first + gap + second
        shown = _read(reply, declared=("list_files",), allow_undeclared=True)
        assert shown == ((reply, "", []) if read is None else ("", "", [("list_files", {}), ("start_task", {"objective": "x"})])), gap
    assert _read(first + "\n" + second, declared=("list_files",)) == (first + "\n" + second, "", [])
    named = {"type": "function", "function": {"name": "list_files"}}
    assert _read(first, declared=("list_files", "get_time"), tool_choice=named) == ("", "", [("list_files", {})])
    assert _read(GCALL, declared=("list_files", "get_time"), tool_choice=named) == (GCALL, "", [])
    assert _read(first, declared=(), tool_choice=named) == (first, "", [])  # no tools declared: nothing to name


@pytest.mark.parametrize("content,tool_calls,passed", [
    (QCALL, None, True),
    ('<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>', None, False),
    (None, [("get_time", "{}")], True),
    (None, [("read_file", '{"path": "a"}')], False),
    (None, [("get_time", "{}"), ("read_file", '{"path": "a"}')], False),
], ids=["get_time-in-the-text", "another-tool-in-the-text", "the-servers-get_time", "the-servers-other-tool",
        "the-servers-get_time-and-another"])
def test_setups_test_passes_only_on_a_call_of_the_tool_it_offered(monkeypatch, tmp_path, content, tool_calls, passed):
    """Setup's Test offers ``get_time`` alone and passes only on a call of it, read from the text or returned by the
    server (review nv-r13 §2): another tool's call, alone or beside it (review nv-r16, Astra), is no proof the model
    calls tools as asked."""
    from ouroboros import config, llm_attempt, settings_scales
    from ouroboros import model_concurrency as mc
    from ouroboros.local_model_probe import run_tool_calling_test

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TOTAL_BUDGET", "10")
    monkeypatch.delenv("OUROBOROS_MODEL_MAX_CONCURRENCY", raising=False)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    monkeypatch.setattr(settings_scales, "effort_range", lambda settings=None: {
        "min": "low", "recommended": "none", "max": "high"})
    mc.reset_for_tests()

    class Completions:
        def create(self, **payload):
            calls = [SimpleNamespace(id="c0", type="function", function=SimpleNamespace(name=name, arguments=arguments))
                     for name, arguments in tool_calls or ()] or None
            message = SimpleNamespace(content=content if payload.get("tools") else "Hello", tool_calls=calls)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(completion_tokens=1))

    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_kwargs: SimpleNamespace(
        chat=SimpleNamespace(completions=Completions()))))
    result = run_tool_calling_test(8766)
    assert (result["tool_call_ok"], result["success"]) == (passed, passed), result
