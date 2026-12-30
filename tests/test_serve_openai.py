"""Unit tests for tools/serve_openai.py (no GPU, CUDA, or downloads required)."""
import json
import pathlib
import subprocess
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import serve_openai as srv


class TestNormalizeMessages(unittest.TestCase):
    def test_converts_tool_call_arguments_json_to_dict_without_mutating_input(self):
        original = [
            {"role": "user", "content": "Weather in Lyon?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Lyon"}'},
                    }
                ],
            },
        ]
        normalized = srv.normalize_messages(original)
        self.assertEqual(
            normalized[1]["tool_calls"],
            [{"function": {"name": "get_weather", "arguments": {"city": "Lyon"}}}],
        )
        # Original input remains untouched.
        self.assertIsInstance(original[1]["tool_calls"][0]["function"]["arguments"], str)

    def test_invalid_tool_call_json_falls_back_to_empty_dict(self):
        msgs = [
            {
                "role": "assistant",
                "tool_calls": [{"function": {"name": "broken", "arguments": "{bad-json"}}],
            }
        ]
        normalized = srv.normalize_messages(msgs)
        self.assertEqual(normalized[0]["tool_calls"][0]["function"]["arguments"], {})


class TestSplitReasoning(unittest.TestCase):
    def test_explicit_think_tags(self):
        reasoning, content = srv.split_reasoning("<think>step 1\nstep 2</think>\nFinal answer.")
        self.assertEqual(reasoning, "step 1\nstep 2")
        self.assertEqual(content, "Final answer.")

    def test_implicit_opening_think_tag(self):
        reasoning, content = srv.split_reasoning("internal thought</think>\nHello!")
        self.assertEqual(reasoning, "internal thought")
        self.assertEqual(content, "Hello!")

    def test_unterminated_think_block(self):
        reasoning, content = srv.split_reasoning("<think>still thinking...")
        self.assertEqual(reasoning, "still thinking...")
        self.assertEqual(content, "")

    def test_plain_content_without_tags(self):
        reasoning, content = srv.split_reasoning("Plain answer")
        self.assertEqual(reasoning, "")
        self.assertEqual(content, "Plain answer")


class TestToolParsingAndCoercion(unittest.TestCase):
    def setUp(self):
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"type": "integer"},
                            "score": {"type": "number"},
                            "exact": {"type": "boolean"},
                            "tags": {"type": "array"},
                            "filters": {"type": "object"},
                            "optional_id": {"type": ["integer", "null"]},
                        },
                    },
                },
            }
        ]
        self.schemas = srv.build_tool_schemas(self.tools)

    def test_parse_single_typed_tool_call(self):
        raw = (
            "Preamble"
            "<tool_call>"
            "<function=search>"
            "<parameter=query>exllamav3</parameter>"
            "<parameter=limit>10</parameter>"
            "<parameter=score>0.95</parameter>"
            "<parameter=exact>true</parameter>"
            '<parameter=tags>["llm", "cuda"]</parameter>'
            '<parameter=filters>{"lang": "en"}</parameter>'
            "<parameter=optional_id>42</parameter>"
            "</function>"
            "</tool_call>"
            "Postscript"
        )
        content, calls = srv.parse_tool_calls(raw, self.schemas)
        self.assertEqual(content, "PreamblePostscript")
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertTrue(call["id"].startswith("call_"))
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "search")
        parsed_args = json.loads(call["function"]["arguments"])
        self.assertEqual(
            parsed_args,
            {
                "query": "exllamav3",
                "limit": 10,
                "score": 0.95,
                "exact": True,
                "tags": ["llm", "cuda"],
                "filters": {"lang": "en"},
                "optional_id": 42,
            },
        )

    def test_unterminated_tool_call_due_to_stop_sequence(self):
        raw = (
            "Thinking done"
            "<tool_call>\n"
            "<function=search>\n"
            "<parameter=query>\nmulti\nline\n</parameter>\n"
            "<parameter=limit>not-an-int</parameter>\n"
            "</function>"
        )
        content, calls = srv.parse_tool_calls(raw, self.schemas)
        self.assertEqual(content, "Thinking done")
        self.assertEqual(len(calls), 1)
        parsed_args = json.loads(calls[0]["function"]["arguments"])
        # Invalid integer keeps the raw string losslessly.
        self.assertEqual(parsed_args, {"query": "multi\nline", "limit": "not-an-int"})

    def test_multiple_tool_calls(self):
        raw = (
            "<tool_call><function=a><parameter=x>1</parameter></function></tool_call>"
            "<tool_call><function=b><parameter=y>2</parameter></function></tool_call>"
        )
        content, calls = srv.parse_tool_calls(raw)
        self.assertEqual(content, "")
        self.assertEqual([c["function"]["name"] for c in calls], ["a", "b"])


class TestToolChoiceDirective(unittest.TestCase):
    def setUp(self):
        self.tools = [
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "function", "function": {"name": "get_time"}},
        ]

    def test_auto_and_none(self):
        self.assertEqual(srv.tool_choice_directive(None, self.tools), (self.tools, None))
        self.assertEqual(srv.tool_choice_directive("auto", self.tools), (self.tools, None))
        self.assertEqual(srv.tool_choice_directive("none", self.tools), (None, None))

    def test_required_and_specific_function(self):
        tools_out, directive = srv.tool_choice_directive("required", self.tools)
        self.assertEqual(tools_out, self.tools)
        self.assertIn("`get_weather` or `get_time`", directive)

        tools_out, directive = srv.tool_choice_directive(
            {"type": "function", "function": {"name": "get_weather"}},
            self.tools,
        )
        self.assertEqual(tools_out, self.tools)
        self.assertIn("`get_weather`", directive)


class TestParseRequest(unittest.TestCase):
    def test_defaults_and_fallbacks(self):
        req, err = srv.parse_request({"messages": [{"role": "user", "content": "hi"}]})
        self.assertIsNone(err)
        self.assertEqual(req["max_tokens"], 1024)
        self.assertAlmostEqual(req["temperature"], 0.6)
        self.assertAlmostEqual(req["top_p"], 0.95)
        self.assertEqual(req["top_k"], 20)
        self.assertIsNone(req["seed"])
        self.assertFalse(req["stream"])
        self.assertEqual(req["model_id"], "qwen3.8-27b-exl3-3.5bpw-wm")

    def test_zero_temperature_and_explicit_nulls_and_string_stop(self):
        req, err = srv.parse_request(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_completion_tokens": 256,
                "temperature": 0.0,
                "top_p": None,
                "top_k": None,
                "seed": 42,
                "stop": "END",
                "stream": True,
            }
        )
        self.assertIsNone(err)
        self.assertEqual(req["max_tokens"], 256)
        self.assertEqual(req["temperature"], 0.0)
        self.assertAlmostEqual(req["top_p"], 0.95)
        self.assertEqual(req["top_k"], 20)
        self.assertEqual(req["seed"], 42)
        self.assertEqual(req["stop"], ["END"])
        self.assertTrue(req["stream"])

    def test_validation_errors(self):
        for bad_body in (
            ["not", "a", "dict"],
            {},
            {"messages": []},
            {"messages": ["not-a-dict"]},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": "hot"},
        ):
            req, err = srv.parse_request(bad_body)
            self.assertIsNone(req)
            self.assertIsInstance(err, str)


class TestCLIAndEngineArgv(unittest.TestCase):
    def test_default_mtp_argv(self):
        args = srv.build_arg_parser().parse_args([])
        argv, use_draft, use_mtp = srv.build_engine_argv(args)
        self.assertTrue(use_draft)
        self.assertTrue(use_mtp)
        self.assertEqual(argv, ["-m", srv.MODEL_DIR, "-gs", "110", "-cs", "65536", "-mtp"])

    def test_dflash2_and_quant_and_cpu_cache_argv(self):
        args = srv.build_arg_parser().parse_args(
            [
                "-m",
                "models/target",
                "-dm",
                "models/dflash2",
                "-gs",
                "22",
                "-cs",
                "262144",
                "-cq",
                "nvfp4",
                "-ccs",
                "16",
                "--host",
                "127.0.0.1",
                "--port",
                "9000",
                "--max_body_mb",
                "128",
            ]
        )
        argv, use_draft, use_mtp = srv.build_engine_argv(args)
        self.assertTrue(use_draft)
        self.assertFalse(use_mtp)
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.port, 9000)
        self.assertEqual(args.max_body_mb, 128)
        self.assertEqual(
            argv,
            [
                "-m",
                "models/target",
                "-gs",
                "22",
                "-cs",
                "262144",
                "-dm",
                "models/dflash2",
                "-cq",
                "nvfp4",
                "-ccs",
                "16.0",
            ],
        )

    def test_no_draft_values(self):
        for flag in ("none", "NONE", "", "-"):
            args = srv.build_arg_parser().parse_args(["-dm", flag])
            argv, use_draft, use_mtp = srv.build_engine_argv(args)
            self.assertFalse(use_draft)
            self.assertFalse(use_mtp)
            self.assertNotIn("-mtp", argv)
            self.assertNotIn("-dm", argv)


class TestStatsHelpers(unittest.TestCase):
    def test_result_new_tokens_and_bump_stats(self):
        class DummyTensor:
            shape = (1, 7)

        self.assertEqual(srv._result_new_tokens({"token_ids": DummyTensor()}), 7)
        self.assertEqual(srv._result_new_tokens({"token_ids": None}), 0)
        self.assertEqual(srv._result_new_tokens("bad"), 0)

        before_p = srv.stats["prompt_tokens_total"]
        before_c = srv.stats["completion_tokens_total"]
        srv._bump_stats(prompt=12, completion=5)
        srv._bump_stats(prompt=0, completion=-3)
        self.assertEqual(srv.stats["prompt_tokens_total"], before_p + 12)
        self.assertEqual(srv.stats["completion_tokens_total"], before_c + 5)


class TestShellScripts(unittest.TestCase):
    def test_shell_scripts_syntax_and_no_hardcoded_home_paths(self):
        for name in ("start.sh", "stop.sh", "run.sh"):
            script = REPO_ROOT / name
            proc = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"bash -n failed for {name}: {proc.stderr}")
            text = script.read_text(encoding="utf-8")
            self.assertNotIn("/home/", text, f"hardcoded /home/ path found in {name}")
            self.assertNotIn("/Users/", text, f"hardcoded /Users/ path found in {name}")


if __name__ == "__main__":
    unittest.main()
