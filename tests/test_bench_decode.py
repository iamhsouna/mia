"""Unit tests for bench_decode.py (no running server required)."""
import pathlib
import sys
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import bench_decode


class TestBenchDecode(unittest.TestCase):
    def test_parse_args_defaults_and_overrides(self):
        default_args = bench_decode.parse_args([])
        self.assertEqual(default_args.max_tokens, 512)
        self.assertEqual(default_args.url, bench_decode.BASE)
        self.assertEqual(default_args.model, bench_decode.MODEL)

        custom_args = bench_decode.parse_args(
            ["256", "--url", "http://127.0.0.1:9999/v1/chat/completions", "--model", "test-m", "--temperature", "0.2"]
        )
        self.assertEqual(custom_args.max_tokens, 256)
        self.assertEqual(custom_args.url, "http://127.0.0.1:9999/v1/chat/completions")
        self.assertEqual(custom_args.model, "test-m")
        self.assertAlmostEqual(custom_args.temperature, 0.2)

    def test_build_payload(self):
        payload = bench_decode.build_payload("my-model", 128, prompt="hello", temperature=0.5)
        self.assertEqual(
            payload,
            {
                "model": "my-model",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 128,
                "temperature": 0.5,
            },
        )

    def test_format_report_normal_and_none_content(self):
        sample = {
            "usage": {"prompt_tokens": 20, "completion_tokens": 100},
            "choices": [
                {
                    "message": {
                        "content": "one two three four",
                        "reasoning_content": "thought one two",
                    }
                }
            ],
        }
        report = bench_decode.format_report(sample, 2.0)
        self.assertIn("prompt tokens        : 20", report)
        self.assertIn("completion tokens    : 100", report)
        self.assertIn("total tokens         : 120", report)
        self.assertIn("decoded text words   : 4", report)
        self.assertIn("overall t/s          : 60.0", report)
        self.assertIn("decode t/s (completion_tokens / elapsed): 50.0", report)

        none_content_sample = {
            "usage": {"prompt_tokens": 10, "completion_tokens": 40},
            "choices": [{"message": {"content": None, "reasoning_content": None}}],
        }
        report_none = bench_decode.format_report(none_content_sample, 0.0)
        self.assertIn("decoded text words   : 0", report_none)
        self.assertNotIn("decode t/s", report_none)


if __name__ == "__main__":
    unittest.main()
