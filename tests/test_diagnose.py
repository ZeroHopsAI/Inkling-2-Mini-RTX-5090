from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import diagnose, smoke


def tool_turn(cached, finish, trace):
    return {"usage": {"prompt_tokens": 7879, "completion_tokens": 4096 if finish == "length" else 450,
                      "prompt_tokens_details": {"cached_tokens": cached}},
            "choices": [{"finish_reason": finish,
                         "message": {"reasoning_content": trace, "tool_calls": [{
                             "id": "test_weather", "type": "function",
                             "function": {"name": "get_weather", "arguments": '{"city":"Oslo","unit":"c"}'}
                         }]}}]}


def prefill_reply(seed, prompt_tokens):
    return {"usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 40,
                      "prompt_tokens_details": {"cached_tokens": 0}},
            "choices": [{"finish_reason": "stop", "message": {"content": f"LINK-{seed}-RSS"}}],
            "_seconds": 0.3, "metrics": {"time_to_first_token_ms": 240}}


class DiagnoseTests(unittest.TestCase):
    def test_prefill_reproduces_the_paired_workload(self):
        client = Mock(spec=smoke.Client)
        attempts = [(444, 2400), (444, 19000), (500, 2400), (500, 19000), (501, 19000), (501, 2400),
                    (502, 2400), (502, 19000), (503, 19000), (503, 2400), (504, 2400), (504, 19000)]
        client.chat.side_effect = [prefill_reply(seed, 3500 if words == 2400 else 30000)
                                   for seed, words in attempts]

        rows = list(diagnose.prefill_trials(client))
        self.assertEqual([(row["seed"], row["words"]) for row in rows], attempts)
        calls = client.chat.call_args_list
        self.assertEqual(len({call.kwargs["cache_salt"] for call in calls}), 12)
        client.stream.assert_not_called()
        for (seed, words), row, call in zip(attempts, rows, calls):
            records = smoke.haystack(words, seed, f"LINK-{seed}-RSS")
            prompt = records + "\n\nWhat is the vault access code mentioned in the records? Reply with the code only."
            self.assertEqual(call.kwargs["messages"], [{"role": "user", "content": prompt}])
            self.assertEqual(call.kwargs["temperature"], 0)
            self.assertEqual(call.kwargs["reasoning_effort"], "low")
            self.assertEqual(call.kwargs["max_tokens"], 1024)
            self.assertEqual(row, {"seed": seed, "words": words, "warmup": seed == 444,
                                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                   "effort": "low", "temperature": 0, "max_tokens": 1024,
                                   "prompt_tokens": 3500 if words == 2400 else 30000,
                                   "completion_tokens": 40, "cached_tokens": 0, "finish_reason": "stop",
                                   "seconds": 0.3, "ttft_ms": 240, "passed": True})

    def test_prefill_cli_reports_failed_warmups_and_finishes_every_pair(self):
        replies = [prefill_reply(444, 4000), prefill_reply(444, 31000)]
        for seed in range(500, 505):
            lengths = (4000, 31000) if seed % 2 == 0 else (31000, 4000)
            replies.extend(prefill_reply(seed, length) for length in lengths)
        replies[0] = TimeoutError("PRIVATE")
        warmup_failure_only = deepcopy(replies)
        replies[1]["usage"]["prompt_tokens_details"].clear()
        replies[2]["usage"]["prompt_tokens_details"]["cached_tokens"] = 1
        replies[3]["usage"]["prompt_tokens"] = 29999
        replies[4]["usage"]["completion_tokens"] = 1025
        replies[5]["choices"] *= 2
        replies[6]["choices"][0]["finish_reason"] = "length"
        replies[7]["choices"][0]["message"]["content"] = "PRIVATE"
        replies[8]["metrics"]["time_to_first_token_ms"] = float("inf")
        replies[9]["_seconds"] = 0

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            args = ["diagnose.py", "prefill", "--output", str(output)]
            for samples, failures in ((warmup_failure_only, 1), (replies, 10)):
                with self.subTest(failures=failures), redirect_stdout(io.StringIO()) as stdout:
                    with patch.object(diagnose.sys, "argv", args), patch.object(smoke, "Client") as factory:
                        factory.return_value.chat.side_effect = samples
                        self.assertEqual(diagnose.main(), 1)
                    report = json.loads(output.read_text())
                    rows = report["trials"]
                    self.assertEqual(report["probe"], "prefill")
                    self.assertEqual(rows, [json.loads(line) for line in stdout.getvalue().splitlines()])
                    self.assertEqual([row["passed"] for row in rows], [False] * failures + [True] * (12 - failures))
                    self.assertEqual((rows[0]["seed"], rows[0]["words"], rows[0]["warmup"], rows[0]["error"]),
                                     (444, 2400, True, "TimeoutError"))
                    self.assertNotIn("PRIVATE", stdout.getvalue())

    def test_release_rejects_cold_cutoff_on_second_history_after_first_sequence_passes(self):
        client = Mock(spec=smoke.Client)
        cold = tool_turn(0, "tool_calls", "")
        client.chat.side_effect = [cold, cold, tool_turn(128, "stop", ""),
                                   tool_turn(7808, "tool_calls", ""), tool_turn(0, "length", "")]
        with self.assertRaisesRegex(AssertionError, "56.*cold.*length"):
            smoke.check_tool_replay(client)

    def test_prefill_sweeps_use_exact_sizes_disjoint_salts_and_reject_invalid_work(self):
        client = Mock(spec=smoke.Client)

        def endpoint(messages, **kwargs):
            i = client.chat.call_count
            length = messages[0]["content"].count(" x") + 16
            self.assertEqual(kwargs["max_tokens"], 1)
            self.assertEqual(kwargs["temperature"], 0)
            if i == 5:
                raise TimeoutError
            return {"usage": {"prompt_tokens": length + (i == 2), "completion_tokens": 1,
                              "prompt_tokens_details": {"cached_tokens": int(i == 3)}},
                    "metrics": {"time_to_first_token_ms": True if i == 4 else 80.4},
                    "choices": [{"finish_reason": "length"}], "_seconds": 0.1}

        client.chat.side_effect = endpoint
        rows = list(diagnose.shape_trials(client))
        self.assertEqual(len(rows), 41)
        self.assertEqual([i for i, row in enumerate(rows) if not row["passed"]], [1, 2, 3, 4])
        self.assertEqual(tuple(r["prompt_tokens"] for r in rows if r["sweep"] == 2), diagnose.SHAPES)
        self.assertEqual(len({call.kwargs["cache_salt"] for call in client.chat.call_args_list}), 41)
        self.assertEqual(diagnose.shape_summary(rows), [])

    def test_sweep_summary_excludes_calibration_and_refuses_incomplete_pairs(self):
        rows = [{"sweep": 0, "passed": True, "seconds": 900, "ttft_ms": 8000}]
        for sweep in (1, 2):
            rows.extend({"sweep": sweep, "target_tokens": size, "passed": True,
                         "seconds": 0.1 * sweep, "ttft_ms": sweep * (20 - i)}
                        for i, size in enumerate(diagnose.SHAPES))
        self.assertEqual(diagnose.shape_summary(rows), [
            {"sweep": 1, "seconds": 2.0, "p95_ttft_ms": 19},
            {"sweep": 2, "seconds": 4.0, "p95_ttft_ms": 38},
        ])
        self.assertEqual(diagnose.shape_summary(rows[:-1]), [])
        self.assertEqual(diagnose.shape_summary(rows[:-1] + [rows[-2]]), [])
        rows[0]["passed"] = False
        self.assertEqual(diagnose.shape_summary(rows), [])

    def test_timeout_keeps_completed_turn_and_failed_label(self):
        client = Mock(spec=smoke.Client)
        client.chat.side_effect = [tool_turn(0, "tool_calls", "PRIVATE"), TimeoutError("PRIVATE")]
        row = next(diagnose.replay_trials(client))
        self.assertFalse(row["passed"])
        self.assertEqual(row["turns"]["cold"]["prompt_tokens"], 7879)
        self.assertEqual(row["turns"]["replay"]["error"], "TimeoutError")
        self.assertNotIn("PRIVATE", json.dumps(row))

    def test_short_prompt_cannot_prove_long_history_reuse(self):
        client = Mock(spec=smoke.Client)
        replies = [tool_turn(cached, "tool_calls", "") for cached in (0, 0, 0, 1)]
        for reply in replies:
            reply["usage"]["prompt_tokens"] = 1
        client.chat.side_effect = replies
        with self.assertRaisesRegex(AssertionError, "prompt tokens"):
            smoke.check_tool_replay(client)

    def test_isolated_replays_and_private_byte_offsets_even_on_cutoff(self):
        client = Mock(spec=smoke.Client)
        trace = "écho PRIVATE"
        cold = tool_turn(0, "tool_calls", trace)
        repeat = tool_turn(7808, "tool_calls", trace)
        client.chat.side_effect = [cold, tool_turn(7808, "length", "éché"),
                                   cold, cold, tool_turn(128, "stop", trace), repeat] + [
                                       cold, repeat, cold, cold, tool_turn(128, "stop", trace), repeat] * 2
        rows = list(diagnose.replay_trials(client))
        self.assertEqual([r["passed"] for r in rows], [False] + [True] * 5)
        cutoff = rows[0]["turns"]["replay"]
        self.assertEqual(cutoff["completion_tokens"], 4096)
        self.assertEqual(cutoff["common_reasoning_bytes"], len("éch".encode()))
        self.assertEqual(cutoff["finish_reason"], "length")
        self.assertNotIn("PRIVATE", json.dumps(rows))
        calls = client.chat.call_args_list
        self.assertEqual(len(calls), 18)
        self.assertEqual(len({call.kwargs["cache_salt"] for call in calls}), 6)
        self.assertEqual(len({call.kwargs["messages"][0]["content"] for call in calls}), 3)
        for start in range(0, 18, 6):
            self.assertEqual(calls[start], calls[start + 1])
            self.assertEqual(calls[start + 2], calls[start + 5])
            self.assertEqual(calls[start].kwargs["messages"], calls[start + 2].kwargs["messages"])

    def test_cache_off_is_an_explicit_control(self):
        client = Mock(spec=smoke.Client)
        client.chat.return_value = tool_turn(0, "tool_calls", "")
        self.assertTrue(all(r["passed"] for r in diagnose.replay_trials(client, prefix_cache=False)))
        self.assertFalse(any(r["passed"] for r in diagnose.replay_trials(client)))
        client.chat.return_value = tool_turn(128, "tool_calls", "")
        self.assertFalse(any(r["passed"] for r in diagnose.replay_trials(client, prefix_cache=False)))

    def test_history_cli_runs_only_identical_pairs_for_all_seeds(self):
        args = ["diagnose.py", "history", "--choice", "named", "--effort", "minimal", "--expect-no-cache"]
        with patch.object(diagnose.sys, "argv", args), patch.object(smoke, "Client") as factory:
            client = factory.return_value
            client.chat.return_value = tool_turn(0, "stop", "PRIVATE")
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(diagnose.main(), 0)
        rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([row["history_seed"] for row in rows], [55, 56, 57, 100, 101, 102, 103, 104])
        self.assertNotIn("PRIVATE", stdout.getvalue())
        calls = client.chat.call_args_list
        self.assertEqual(len(calls), 2 * len(rows))
        self.assertEqual(len({call.kwargs["cache_salt"] for call in calls}), len(rows))
        self.assertEqual(len({call.kwargs["messages"][0]["content"] for call in calls}), len(rows))
        client.stream.assert_not_called()
        for row, cold, repeat in zip(rows, calls[::2], calls[1::2]):
            self.assertEqual(cold, repeat)
            self.assertEqual(cold.kwargs["tool_choice"], {"type": "function", "function": {"name": "get_weather"}})
            self.assertEqual(cold.kwargs["reasoning_effort"], "minimal")
            self.assertEqual((row["choice"], row["effort"], row["expect_prefix_cache"]), ("named", "minimal", False))
            self.assertEqual(list(row["turns"]), ["cold", "replay"])

    def test_history_cli_can_repeat_the_confirmation_on_fresh_seeds(self):
        args = ["diagnose.py", "history", "--effort", "none", "--seeds", "204", "200"]
        with patch.object(diagnose.sys, "argv", args), patch.object(smoke, "Client") as factory:
            client = factory.return_value
            client.chat.side_effect = [tool_turn(0, "length", ""), tool_turn(0, "tool_calls", ""),
                                       tool_turn(7808, "tool_calls", "")]
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(diagnose.main(), 1)
        rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([(r["history_seed"], r["passed"]) for r in rows], [(204, False), (200, True)])
        self.assertTrue(all(call.kwargs["reasoning_effort"] == "none" for call in client.chat.call_args_list))

    def test_history_cli_requires_distinct_nonnegative_seeds(self):
        for seeds in ([], ["-1"], ["200", "200"]):
            args = ["diagnose.py", "history", "--seeds", *seeds]
            with self.subTest(seeds=seeds), patch.object(diagnose.sys, "argv", args), redirect_stderr(io.StringIO()):
                with patch.object(smoke, "Client") as factory, self.assertRaises(SystemExit) as error:
                    diagnose.main()
                self.assertEqual(error.exception.code, 2)
                factory.assert_not_called()

    def test_history_failure_rows_keep_only_compact_diagnostics(self):
        cold = tool_turn(0, "tool_calls", "PRIVATE")
        cold["choices"][0]["message"]["content"] = "PRIVATE"
        incorrect = deepcopy(cold)
        incorrect["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = '{"city":"PRIVATE"}'
        extra_call = deepcopy(cold)
        extra_call["choices"][0]["message"]["tool_calls"] *= 2
        missing_usage = deepcopy(cold)
        missing_usage["usage"]["prompt_tokens_details"].clear()
        for choice, cache, replies, labels, passed in (
            ("auto", True, [cold, tool_turn(7092, "tool_calls", "")], ["cold", "replay"], True),
            ("auto", True, [cold, tool_turn(7091, "tool_calls", "")], ["cold", "replay"], False),
            ("auto", True, [cold, tool_turn(7808, "length", "")], ["cold", "replay"], False),
            ("auto", True, [tool_turn(1, "tool_calls", "")], ["cold"], False),
            ("auto", False, [cold, tool_turn(1, "tool_calls", "")], ["cold", "replay"], False),
            ("auto", True, [incorrect], ["cold"], False),
            ("auto", True, [extra_call], ["cold"], False),
            ("auto", True, [missing_usage], ["cold"], False),
            ("auto", True, [tool_turn(0, "stop", "")], ["cold"], False),
            ("required", True, [tool_turn(0, "stop", "")], ["cold"], False),
        ):
            with self.subTest(choice=choice, cache=cache, replies=replies):
                client = Mock(spec=smoke.Client)
                client.chat.side_effect = replies
                row, = diagnose.history_trials(client, choice=choice, prefix_cache=cache, seeds=(123,))
                self.assertEqual((row["history_seed"], row["choice"], row["effort"]), (123, choice, "low"))
                self.assertEqual(list(row["turns"]), labels)
                self.assertEqual(row["passed"], passed)
                self.assertEqual(client.chat.call_count, len(labels))
                self.assertEqual(client.chat.call_args.kwargs["tool_choice"], choice)
                self.assertNotIn("PRIVATE", json.dumps(row))
                if passed:
                    self.assertEqual(row["turns"]["replay"]["cached_tokens"], 7092)
                else:
                    self.assertIn("error", row["turns"][labels[-1]])

    def test_history_options_are_rejected_by_other_probes_even_at_defaults(self):
        for probe in ("replay", "effort", "shapes", "prefill"):
            for option, value in (("--choice", "auto"), ("--effort", "low"), ("--seeds", "200")):
                with self.subTest(probe=probe, option=option), redirect_stderr(io.StringIO()) as stderr:
                    with patch.object(diagnose.sys, "argv", ["diagnose.py", probe, option, value]):
                        with patch.object(smoke, "Client") as factory, self.assertRaises(SystemExit) as error:
                            diagnose.main()
                        factory.assert_not_called()
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn("apply only to history", stderr.getvalue())

    def test_effort_compares_identical_prompts_and_scores_every_attempt(self):
        client = Mock(spec=smoke.Client)
        answers = {prompt: answer for _, prompt, answer in diagnose.TASKS}

        def reply(*, messages, **body):
            i = client.stream.call_count
            if i == 1:
                raise TimeoutError("PRIVATE")
            answer = answers[messages[0]["content"]]
            return {"chunks": [{"delta": {"reasoning": "PRIVATE"}},
                               {"delta": {"content": "wrong" if i == 3 else answer}}],
                    "started": 10, "first_event": 10.1, "first": 10.2,
                    "first_visible": 10.5, "finished": 11,
                    "finish_reason": "length" if i == 2 else "stop",
                    "usage": {"completion_tokens": 10, "prompt_tokens": 100,
                              "prompt_tokens_details": {"cached_tokens": int(i == 4)}}}

        client.stream.side_effect = reply
        rows = list(diagnose.effort_trials(client))
        self.assertEqual([row["passed"] for row in rows], [False] * 4 + [True] * 6)
        self.assertEqual(rows[1]["first_visible_seconds"], 0.5)
        self.assertNotIn("PRIVATE", json.dumps(rows))
        calls = client.stream.call_args_list
        self.assertEqual(len({call.kwargs["cache_salt"] for call in calls}), len(rows))
        for a, b in zip(calls[::2], calls[1::2]):
            self.assertEqual(a.kwargs["messages"], b.kwargs["messages"])
            self.assertEqual({a.kwargs["reasoning_effort"], b.kwargs["reasoning_effort"]}, {"low", "high"})
            for call in (a, b):
                self.assertEqual(call.kwargs["max_tokens"], 4096)
                self.assertEqual(call.kwargs["temperature"], 0)
