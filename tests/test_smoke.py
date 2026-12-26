from contextlib import ExitStack
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import unittest
from unittest.mock import Mock, patch

from scripts import ask, smoke


class CliTests(unittest.TestCase):
    def test_default_runs_each_check_once(self):
        names = ("basic", "reasoning_effort", "cutoff", "tools", "tool_replay",
                 "tools_stream", "tools_nested_stream", "json_schema", "vision",
                 "retrieval", "cache_history_edit", "concurrency", "overlap", "speed")
        with ExitStack() as stack:
            checks = {name: stack.enter_context(patch.object(smoke, f"check_{name}", return_value={}))
                      for name in names}
            stack.enter_context(patch.object(sys, "argv", ["smoke.py"]))
            stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
            with self.assertRaises(SystemExit) as status:
                smoke.main()
            self.assertEqual(status.exception.code, 0)
            for name, check in checks.items():
                self.assertEqual(check.call_count, 1, name)

    def test_invalid_workload_exits_before_constructing_client(self):
        for option, value in (("--streams", "0"), ("--speed-rounds", "-1"),
                              ("--retrieval-words", "0"), ("--concurrent-words", "0"),
                              ("--streams", "1.5"), ("--timeout", "nan"),
                              ("--timeout", "inf"), ("--timeout", "0")):
            with self.subTest(option=option, value=value), patch.object(smoke, "Client") as client, \
                    patch.object(sys, "argv", ["smoke.py", "--checks", "speed", option, value]), \
                    patch("sys.stderr", new_callable=io.StringIO), patch("sys.stdout", new_callable=io.StringIO):
                with self.assertRaises(SystemExit) as status:
                    smoke.main()
                self.assertEqual(status.exception.code, 2)
                client.assert_not_called()

    def test_refuses_optimized_python(self):
        run = subprocess.run(
            [sys.executable, "-O", "-B", str(Path(smoke.__file__).resolve()), "--help"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("assertions", run.stderr)


def sse(*events, done=True):
    body = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    return io.BytesIO(body + (b"data: [DONE]\n\n" if done else b""))


def chunk(delta=None, finish=None):
    return {"choices": [{"index": 0, "finish_reason": finish, "delta": delta or {}}]}


def chat_reply(content, finish="stop", **fields):
    return {"choices": [{"message": {"content": content}, "finish_reason": finish}], **fields}


def chat_body(data):
    return io.BytesIO(json.dumps(data).encode())


def tool_reply(city, unit, name="get_weather"):
    data = chat_reply(None, "tool_calls")
    data["choices"][0]["message"]["tool_calls"] = [{
        "id": "call_smoke", "type": "function", "function": {
            "name": name, "arguments": json.dumps({"city": city, "unit": unit}),
        },
    }]
    return data


def streamed_tool(name, fragments, finish="tool_calls"):
    deltas = [chunk({"tool_calls": [{"index": 0, "id": "call_smoke", "type": "function",
                                    "function": {"name": name, "arguments": fragments[0]}}]})]
    deltas.extend(chunk({"tool_calls": [{"index": 0, "function": {"arguments": part}}]}) for part in fragments[1:])
    return sse(*deltas, chunk(finish=finish), {"metrics": {"active": True}})


class StreamTests(unittest.TestCase):
    def setUp(self):
        self.client = smoke.Client("http://unused.invalid/v1", "inkling", 1)

    def test_short_answer_stream_uses_bounded_profile_and_only_prints_visible_text(self):
        response = sse(chunk({"reasoning": "private"}), chunk({"content": "3"}), chunk({"content": "91"}, "stop"))
        with patch.object(smoke.urllib.request, "urlopen", return_value=response) as urlopen, \
                patch("sys.stdout", new_callable=io.StringIO) as out:
            ask.answer(self.client, "17 * 23?")
        self.assertEqual(out.getvalue(), "391\n")
        body = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertEqual(body["max_tokens"], 4096)
        self.assertEqual(body["temperature"], 0)
        self.assertTrue(body["stream"])
        self.assertEqual(urlopen.call_count, 1)

    def test_short_answer_fails_on_cutoff_empty_answer_error_and_tool_fragments(self):
        for event in (chunk({"content": "partial"}, "length"), chunk({"reasoning": "private"}, "stop"),
                      chunk({"tool_calls": [{"index": 0}]}, "stop"),
                      {"error": {"message": "failed"}}):
            with self.subTest(event=event), patch.object(smoke.urllib.request, "urlopen", return_value=sse(event)), \
                    patch("sys.stdout", new_callable=io.StringIO) as out, self.assertRaises(RuntimeError):
                ask.answer(self.client, "test")
            self.assertNotIn("private", out.getvalue())

    def test_tool_latency_excludes_empty_delta_and_delayed_usage(self):
        response = streamed_tool("get_weather", ['{"city":"Oslo",', '"unit":"c"}', "   "])
        with patch.object(smoke.urllib.request, "urlopen", return_value=response), \
                patch.object(smoke.time, "monotonic", side_effect=[0, 1, 2, 3, 4, 5, 6]):
            report = smoke.check_tools_stream(self.client)
        self.assertEqual(report["complete_call_seconds"], 2)
        self.assertEqual(report["total_seconds"], 6)

    def test_multiple_choices_with_same_index_in_one_event_are_invalid(self):
        event = {"choices": [chunk({"content": v})["choices"][0] for v in ("a", "b")]}
        with patch.object(smoke.urllib.request, "urlopen", return_value=sse(event, chunk(finish="stop"))):
            with self.assertRaisesRegex(AssertionError, "choice"):
                self.client.stream(messages=[])

    def test_rejects_eof_without_done_even_with_finish_and_usage(self):
        response = sse(chunk({"content": "ok"}), chunk(finish="stop"),
                       {"usage": {"completion_tokens": 1}}, done=False)
        with patch.object(smoke.urllib.request, "urlopen", return_value=response):
            with self.assertRaisesRegex(RuntimeError, r"\[DONE\]"):
                self.client.stream(messages=[])

    def test_stops_reading_at_done(self):
        response = sse(chunk({"content": "ok"}), chunk(finish="stop"))
        response.seek(0, io.SEEK_END)
        response.write(b"data: not json\n\n")
        response.seek(0)
        with patch.object(smoke.urllib.request, "urlopen", return_value=response):
            self.assertEqual(len(self.client.stream(messages=[])["chunks"]), 2)

    def test_speed_distinguishes_timings_and_reports_length_without_draft_metrics(self):
        usage = {"completion_tokens": 1024, "prompt_tokens": 50, "prompt_tokens_details": {"cached_tokens": 17}}
        metrics = {"tokens_per_second": 200}
        events = (chunk({"role": "assistant"}), chunk({"reasoning_content": "thinking"}),
                  chunk({"content": "visible"}), chunk(finish="length"),
                  {"choices": [], "usage": usage, "metrics": metrics})
        clock = [0]

        class TimedResponse(io.BytesIO):
            def __iter__(self):
                for line in iter(self.readline, b""):
                    if line.startswith(b"data:"):
                        clock[0] += 1
                    yield line

        with patch.object(smoke.urllib.request, "urlopen", side_effect=lambda *a, **k: TimedResponse(sse(*events).getvalue())), \
             patch.object(smoke.time, "monotonic", side_effect=lambda: clock[0]):
            samples = smoke.check_speed(self.client, 1)["samples"]
        self.assertEqual(len(samples), 2)
        for sample in samples:
            self.assertEqual(sample.get("first_event_seconds"), 1)
            self.assertEqual(sample["ttft_seconds"], 2)
            self.assertEqual(sample.get("first_visible_seconds"), 3)
            self.assertEqual(sample.get("finish_reason"), "length")
            self.assertEqual(sample.get("cached_tokens"), 17)
            self.assertEqual(sample.get("generation_seconds"), 1)
            self.assertEqual(sample.get("total_seconds"), 6)
            self.assertEqual(sample["decode_tokens_per_second"], 1023)
            self.assertEqual(sample.get("server_metrics"), metrics)
            self.assertIsNone(sample["mean_acceptance_length"])

    def test_speed_rejects_missing_finish(self):
        events = (chunk({"content": "visible"}), {"usage": {"completion_tokens": 10}})
        with patch.object(smoke.urllib.request, "urlopen", side_effect=lambda *a, **k: sse(*events)):
            with self.assertRaisesRegex(AssertionError, "finish_reason"):
                smoke.check_speed(self.client, 1)

    def test_speed_rejects_reasoning_only(self):
        events = (chunk({"reasoning": "thinking"}), chunk(finish="length"),
                  {"usage": {"completion_tokens": 1024}})
        with patch.object(smoke.urllib.request, "urlopen", side_effect=lambda *a, **k: sse(*events)):
            with self.assertRaisesRegex(AssertionError, "visible"):
                smoke.check_speed(self.client, 1)

    def test_speed_rejects_invalid_completion_counts(self):
        for tokens in (True, 1.0, 0, 1025):
            with self.subTest(tokens=tokens), patch.object(
                smoke.urllib.request, "urlopen",
                return_value=sse(chunk({"content": "visible"}, "stop"),
                                 {"choices": [], "usage": {"completion_tokens": tokens}})
            ):
                with self.assertRaisesRegex(AssertionError, "completion tokens"):
                    smoke.check_speed(self.client, 1)

    def test_cutoff_probes_both_transports_with_one_token(self):
        sent = []

        def endpoint(request, **kwargs):
            body = json.loads(request.data)
            sent.append(body)
            usage = {"completion_tokens": 1}
            if body.get("stream"):
                return sse(chunk({"reasoning": "A"}), chunk(finish="length"), {"usage": usage})
            return chat_body(chat_reply(None, "length", usage=usage))

        with patch.object(smoke.urllib.request, "urlopen", side_effect=endpoint):
            with patch.object(sys, "argv", ["smoke.py", "--checks", "cutoff"]), patch("sys.stdout", new_callable=io.StringIO) as out:
                with self.assertRaises(SystemExit) as exit_status:
                    smoke.main()
        self.assertEqual(exit_status.exception.code, 0, out.getvalue())
        self.assertIn("PASS cutoff", out.getvalue())
        self.assertEqual({bool(body.get("stream")) for body in sent}, {False, True})
        self.assertEqual([body["max_tokens"] for body in sent], [1, 1])

    def test_cutoff_rejects_stop_or_inconsistent_usage(self):
        for finish, count in [("stop", 1), ("length", 2), ("length", True), ("length", 1.0)]:
            with self.subTest(finish=finish, count=count):
                response = chat_body(chat_reply("A", finish, usage={"completion_tokens": count}))
                streamed = sse(chunk(finish="length"), {"usage": {"completion_tokens": 1}})
                with patch.object(smoke.urllib.request, "urlopen", side_effect=[response, streamed]):
                    with self.assertRaises(AssertionError):
                        smoke.check_cutoff(self.client)

    def test_nested_tool_schema_and_fragmented_values(self):
        response = streamed_tool("record_probe", ['{"count":', '3,"enabled":tr', 'ue,"target":{"label":', '"delta"}}'])
        with patch.object(smoke.urllib.request, "urlopen", return_value=response) as urlopen:
            with patch.object(sys, "argv", ["smoke.py", "--checks", "tools_nested_stream"]), patch("sys.stdout", new_callable=io.StringIO) as out:
                with self.assertRaises(SystemExit) as exit_status:
                    smoke.main()
        self.assertEqual(exit_status.exception.code, 0, out.getvalue())
        self.assertIn('"target": {"label": "delta"}', out.getvalue())
        body = json.loads(urlopen.call_args.args[0].data)
        self.assertTrue(body["stream"])
        schema = body["tools"][0]["function"]["parameters"]
        self.assertEqual(list(schema["properties"]), ["count", "enabled", "target"])
        self.assertEqual([p["type"] for p in schema["properties"].values()], ["integer", "boolean", "object"])
        self.assertEqual(schema["properties"]["target"]["required"], ["label"])

    def test_nested_tool_rejects_coerced_primitives_and_wrong_order(self):
        for arguments in ('{"count":3,"enabled":1,"target":{"label":"delta"}}',
                          '{"count":3.0,"enabled":true,"target":{"label":"delta"}}',
                          '{"count":3,"enabled":true,"target":{"label":"other"}}',
                          '{"target":{"label":"delta"},"count":3,"enabled":true}',
                          '{"count":3,"enabled":true,"target":{"label":"discarded","label":"delta"}}'):
            with self.subTest(arguments=arguments):
                response = streamed_tool("record_probe", [arguments])
                with patch.object(smoke.urllib.request, "urlopen", return_value=response):
                    with self.assertRaisesRegex(AssertionError, "arguments|order"):
                        smoke.check_tools_nested_stream(self.client)

    def test_tool_stream_rejects_bad_identity_mixed_choices_and_late_deltas(self):
        call = {"index": 0, "id": "call_1", "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Oslo",'}}
        tail = {"index": 0, "function": {"arguments": '"unit":"c"}'}}
        finish = chunk(finish="tool_calls")
        for first, last, choice_index, finish_early in (
            ({k: v for k, v in call.items() if k not in ("id", "type")}, tail, 0, False),
            ({**call, "id": 3}, tail, 0, False),
            ({**call, "id": "  "}, tail, 0, False),
            ({**call, "type": "other"}, tail, 0, False),
            ({**call, "index": False}, tail, 0, False),
            (call, tail, 1, False),
            (call, {**tail, "id": "call_2"}, 0, False),
            (call, {**tail, "type": "other"}, 0, False),
            (call, tail, 0, True),
        ):
            with self.subTest(first=first, last=last, choice_index=choice_index, finish_early=finish_early):
                initial = chunk({"tool_calls": [first]})
                continuation = chunk({"tool_calls": [last]})
                continuation["choices"][0]["index"] = choice_index
                events = (initial, finish, continuation) if finish_early else (initial, continuation, finish)
                with patch.object(smoke.urllib.request, "urlopen", return_value=sse(*events, {"metrics": {"active": True}})):
                    with self.assertRaises(AssertionError):
                        smoke.check_tools_stream(self.client)

    def test_nested_probe_forbids_visible_text(self):
        call = {"index": 0, "id": "call_1", "type": "function", "function": {
            "name": "record_probe", "arguments": '{"count":3,"enabled":true,"target":{"label":"delta"}}'}}
        for content in ("", "unexpected"):
            with self.subTest(content=content), patch.object(
                smoke.urllib.request, "urlopen",
                return_value=sse(chunk({"content": content, "tool_calls": [call]}, "tool_calls"))
            ):
                if content:
                    with self.assertRaisesRegex(AssertionError, "visible"):
                        smoke.check_tools_nested_stream(self.client)
                else:
                    smoke.check_tools_nested_stream(self.client)

    def test_cutoff_accepts_hidden_token(self):
        usage = {"completion_tokens": 1}
        responses = [chat_body(chat_reply(None, "length", usage=usage)),
                     sse(chunk(finish="length"), {"choices": [], "usage": usage})]
        with patch.object(smoke.urllib.request, "urlopen", side_effect=responses):
            self.assertEqual(smoke.check_cutoff(self.client)["stream"]["completion_tokens"], 1)

    def test_streamed_weather_rejects_wrong_unit(self):
        response = streamed_tool("get_weather", ['{"city":"Oslo","unit":"f"}'])
        with patch.object(smoke.urllib.request, "urlopen", return_value=response):
            with self.assertRaisesRegex(AssertionError, "arguments"):
                smoke.check_tools_stream(self.client)


class FunctionalTests(unittest.TestCase):
    def test_json_schema_rejects_duplicate_keys(self):
        client = Mock(spec=smoke.Client)
        client.chat.return_value = chat_reply(
            '{"city":"discarded","city":"Tokyo","country":"Japan","population_millions":14}')
        with self.assertRaisesRegex(AssertionError, "duplicate"):
            smoke.check_json_schema(client)

    def test_unstreamed_tools_reject_invalid_id_and_arguments(self):
        for fields in ({"id": 7}, {"id": " "}, {"function": {"name": "get_weather", "arguments": "{}{"}},
                       {"function": {"name": "get_weather", "arguments": {"city": "Lisbon", "unit": "c"}}}):
            with self.subTest(fields=fields):
                client = Mock(spec=smoke.Client)
                reply = tool_reply("Lisbon", "c")
                reply["choices"][0]["message"]["tool_calls"][0].update(fields)
                client.chat.return_value = reply
                with self.assertRaisesRegex(AssertionError, "id|arguments"):
                    smoke.check_tools(client)

    def test_replay_rejects_invalid_usage_on_any_leg(self):
        for leg, field, value in (
            (0, "cached_tokens", False), (1, "cached_tokens", -1), (2, "cached_tokens", 7880),
            (0, "prompt_tokens", 7879.0), (3, "prompt_tokens", 7800),
            (1, "completion_tokens", True), (2, "completion_tokens", 4097),
        ):
            with self.subTest(leg=leg, field=field, value=value):
                client = Mock(spec=smoke.Client)
                replies = [tool_reply("Oslo", "c") for _ in range(4)]
                for reply, cached in zip(replies, (0, 0, 128, 7500)):
                    reply["usage"] = {"prompt_tokens": 7879, "completion_tokens": 20,
                                      "prompt_tokens_details": {"cached_tokens": cached}}
                usage = replies[leg]["usage"]
                (usage["prompt_tokens_details"] if field == "cached_tokens" else usage)[field] = value
                client.chat.side_effect = replies
                with self.assertRaisesRegex(AssertionError, field.replace("_tokens", " token")):
                    smoke.check_tool_replay(client)

    def test_json_schema_checks_values_not_only_shape(self):
        for values, good in [
            ({"city": "Tokyo", "country": "Japan", "population_millions": 14}, True),
            ({"city": "Kyoto", "country": "Japan", "population_millions": 14}, False),
            ({"city": "Tokyo", "country": "Japan", "population_millions": True}, False),
        ]:
            with self.subTest(values=values):
                client = Mock(spec=smoke.Client)
                client.chat.return_value = chat_reply(json.dumps(values))
                if good:
                    self.assertEqual(smoke.check_json_schema(client)["parsed"], values)
                else:
                    with self.assertRaisesRegex(AssertionError, "structured answer"):
                        smoke.check_json_schema(client)

    def test_cache_history_edit_repeats_and_restores_prior_turn(self):
        sent = []
        salts = []

        def endpoint(request, **kwargs):
            body = json.loads(request.data)
            turns = body["messages"]
            sent.append(turns)
            salts.append(body.get("cache_salt"))
            code, = re.findall(r"vault access code is ([A-Z0-9-]+)\.", turns[0]["content"])
            return chat_body(chat_reply(code, usage={"prompt_tokens": 2400,
                "prompt_tokens_details": {"cached_tokens": 0 if len(sent) in (1, 3) else 2304}}))

        with patch.object(smoke.urllib.request, "urlopen", side_effect=endpoint):
            with patch.object(sys, "argv", ["smoke.py", "--checks", "cache_history_edit"]), patch("sys.stdout", new_callable=io.StringIO) as out:
                with self.assertRaises(SystemExit) as exit_status:
                    smoke.main()
        self.assertEqual(exit_status.exception.code, 0, out.getvalue())
        self.assertIn("PASS cache_history_edit", out.getvalue())
        first, repeat, edited, rerepeat, restored = sent
        self.assertTrue(salts[0])
        self.assertEqual(len(set(salts)), 1)
        self.assertEqual(first, repeat)
        self.assertEqual(first, restored)
        self.assertEqual(edited, rerepeat)
        self.assertEqual([turn["role"] for turn in first], ["user", "assistant", "user"])
        self.assertEqual(first[1:], edited[1:])
        original, revised = (turns[0]["content"] for turns in (first, edited))
        self.assertGreater(len(original.split()), 1000)
        self.assertNotEqual(original, revised)
        self.assertEqual(re.sub(r"vault access code is [A-Z0-9-]+", "CODE", original),
                         re.sub(r"vault access code is [A-Z0-9-]+", "CODE", revised))

    def test_cache_history_edit_rejects_stale_answers_and_incorrect_reuse(self):
        for stale, cold, repeat, error in ((True, 0, 2304, "visible answer"), (False, 0, 0, "cache hit"),
                                           (False, 0, 1, "cache hit"), (False, 900, 2304, "uncached")):
            with self.subTest(stale=stale, cold=cold, repeat=repeat):
                client = Mock(spec=smoke.Client)
                original = []

                def endpoint(messages, **kwargs):
                    code, = re.findall(r"vault access code is ([A-Z0-9-]+)\.", messages[0]["content"])
                    if not original:
                        original.append(code)
                    hit = cold if client.chat.call_count == 1 else repeat
                    return chat_reply(original[0] if stale else code, usage={"prompt_tokens": 2400,
                        "prompt_tokens_details": {"cached_tokens": hit}})

                client.chat.side_effect = endpoint
                with self.assertRaisesRegex(AssertionError, error):
                    smoke.check_cache_history_edit(client)

    def test_cold_retrieval_rejects_prior_hits_and_missing_accounting(self):
        client = Mock(spec=smoke.Client)
        for details in ({}, {"cached_tokens": 128}):
            client.chat.return_value = chat_reply("QX-4471-ZETA", usage={
                "prompt_tokens": 170, "prompt_tokens_details": details}, _seconds=0.1)
            with self.assertRaisesRegex(AssertionError, "cache"):
                smoke.check_retrieval(client, 50)

    def test_edit_probe_requires_real_lengths_per_unchanged_history(self):
        for lengths in [(1,) * 5, (2400, 1, 2300, 2300, 2400), (2400, 2400, 2300, 2500, 2400),
                        (2400, 2400, 2300, 2300, 2500), (2400, 2400, 2300, 2300, 2400)]:
            with self.subTest(lengths=lengths):
                client = Mock(spec=smoke.Client)
                client.chat.side_effect = [
                    chat_reply("EDIT-7914-OMEGA" if i in (2, 3) else "EDIT-3487-ALPHA",
                               usage={"prompt_tokens": length, "prompt_tokens_details":
                                      {"cached_tokens": 0 if i in (0, 2) else length}})
                    for i, length in enumerate(lengths)
                ]
                if lengths == (2400, 2400, 2300, 2300, 2400):
                    self.assertEqual(smoke.check_cache_history_edit(client)["restore"]["prompt_tokens"], 2400)
                else:
                    with self.assertRaisesRegex(AssertionError, "prompt token"):
                        smoke.check_cache_history_edit(client)

    def test_weather_tool_checks_exact_calls_and_visible_followup(self):
        for index, wrong_reply, error in [
            (None, None, None),
            (0, tool_reply("Lisbon", "f"), "arguments"),
            (1, chat_reply("119"), "visible answer"),
            (2, tool_reply("Paris", "c", "other"), "name"),
            (3, tool_reply("Rome", "c"), "arguments"),
        ]:
            with self.subTest(index=index, error=error):
                client = Mock(spec=smoke.Client)
                replies = [tool_reply("Lisbon", "c"), chat_reply("19"), tool_reply("Paris", "c"), tool_reply("Rome", "f")]
                if index is not None:
                    replies[index] = wrong_reply
                client.chat.side_effect = replies
                if error:
                    with self.assertRaisesRegex(AssertionError, error):
                        smoke.check_tools(client)
                else:
                    result = smoke.check_tools(client)
                    self.assertEqual(result, {"arguments": {"city": "Lisbon", "unit": "c"}, "followup": "19"})
                    synthetic = client.chat.call_args_list[1].kwargs["messages"][-1]
                    self.assertEqual(synthetic["tool_call_id"], "call_smoke")
                    self.assertEqual(json.loads(synthetic["content"])["temp_c"], 19)

    def test_only_named_tool_can_finish_with_stop_and_must_still_match(self):
        for index, finish, valid in ((2, "stop", True), (2, "length", False),
                                     (0, "stop", False), (3, "stop", False)):
            client = Mock(spec=smoke.Client)
            replies = [tool_reply("Lisbon", "c"), chat_reply("19"), tool_reply("Paris", "c"), tool_reply("Rome", "f")]
            replies[index]["choices"][0]["finish_reason"] = finish
            client.chat.side_effect = replies
            if valid:
                smoke.check_tools(client)
            else:
                with self.assertRaisesRegex(AssertionError, "finish_reason"):
                    smoke.check_tools(client)
        client = Mock(spec=smoke.Client)
        client.chat.side_effect = [tool_reply("Lisbon", "c"), chat_reply("19"), chat_reply("no tool")]
        with self.assertRaisesRegex(AssertionError, "expected one weather"):
            smoke.check_tools(client)

    def test_long_tool_replay_requires_correct_cached_call_without_cutoff(self):
        for finish, hit, expected_error in [
            ("tool_calls", 7808, None), ("length", 7808, "length"),
            ("tool_calls", 0, "cache hit"), ("tool_calls", 128, "cache hit"),
            ("tool_calls", 7091, "cache hit"), ("tool_calls", 7092, None),
            ("tool_calls", 7879, None), ("tool_calls", 7880, "cache hit"),
            ("tool_calls", 7808.0, "cache hit"),
        ]:
            client = Mock(spec=smoke.Client)
            replies = [tool_reply("Oslo", "c") for _ in range(4)]
            for reply, cached in zip(replies, [0, 0, 128, hit]):
                reply["usage"] = {"prompt_tokens": 7879, "completion_tokens": 467,
                                  "prompt_tokens_details": {"cached_tokens": cached}}
            replies[2]["choices"][0]["finish_reason"] = "stop"
            replies[-1]["choices"][0]["finish_reason"] = finish
            client.chat.side_effect = [*replies, replies[0], replies[-1]]
            if expected_error:
                with self.assertRaisesRegex(AssertionError, expected_error):
                    smoke.check_tool_replay(client)
            else:
                result = smoke.check_tool_replay(client)
                self.assertEqual(result["replay"]["cached_tokens"], hit)
                first, required, named, repeat, other, other_repeat = client.chat.call_args_list
                self.assertEqual(first, repeat)
                self.assertEqual(first.kwargs["tool_choice"], "auto")
                self.assertEqual(required.kwargs["tool_choice"], "required")
                self.assertEqual(named.kwargs["tool_choice"]["function"]["name"], "get_weather")
                self.assertEqual(len({call.kwargs["cache_salt"] for call in client.chat.call_args_list[:4]}), 1)
                self.assertEqual(other, other_repeat)
                self.assertNotEqual(first.kwargs["cache_salt"], other.kwargs["cache_salt"])
                self.assertNotEqual(first.kwargs["messages"], other.kwargs["messages"])

    def test_basic_rejects_a_correct_looking_truncated_answer(self):
        client = Mock(spec=smoke.Client)
        data = chat_reply("391, Canberra", "length", metrics={"active": True})
        data["choices"][0]["message"]["reasoning"] = "thought"
        client.chat.return_value = data
        with self.assertRaisesRegex(AssertionError, "finish_reason.*length"):
            smoke.check_basic(client)

    def test_loose_visible_matches_do_not_pass(self):
        cases = [
            ("basic", smoke.check_basic, "Not 391, Canberra", {"metrics": {"active": True}}),
            ("effort", smoke.check_reasoning_effort, "13", {"usage": {"prompt_tokens": 1, "completion_tokens": 1}}),
            ("vision", smoke.check_vision, "not red, green, blue, yellow", {}),
            ("retrieval", lambda client: smoke.check_retrieval(client, 50), "XQX-4471-ZETA", {
                "usage": {"prompt_tokens": 1}, "_seconds": 0,
            }),
        ]
        for name, run, content, fields in cases:
            with self.subTest(check=name):
                client = Mock(spec=smoke.Client)
                data = chat_reply(content, **fields)
                data["choices"][0]["message"]["reasoning"] = "thought"
                client.chat.return_value = data
                with self.assertRaisesRegex(AssertionError, "visible answer"):
                    run(client)


class ParallelTests(unittest.TestCase):
    def test_shortened_workloads_cannot_pass_as_250k_or_32k(self):
        for words, tokens in ((149000, 131072), (19000, 8192)):
            client = Mock(spec=smoke.Client)
            client.chat.return_value = chat_reply("exact", usage={"prompt_tokens": tokens,
                "prompt_tokens_details": {"cached_tokens": 0}}, _seconds=0.1)
            with self.subTest(words=words), patch.object(smoke, "haystack", return_value="records"):
                with self.assertRaisesRegex(AssertionError, "prompt tokens"):
                    smoke.retrieval_job(client, words, 0, "exact", 1024)()

    def test_parallel_success_requires_overlapping_intervals(self):
        with patch.object(smoke.time, "monotonic", return_value=0):
            with self.assertRaisesRegex(AssertionError, "overlap"):
                smoke.run_parallel({"left": dict, "right": dict})
            results, _ = smoke.run_parallel({"solo": dict})
            self.assertIn("solo", results)

    def test_all_prompts_ready_before_first_dispatch_and_intervals_overlap(self):
        client = Mock(spec=smoke.Client)
        rendezvous = threading.Barrier(3)
        prepared = []

        def prepare(words, seed, code):
            prepared.append(code)
            return code

        def request(messages, cache_salt, **kwargs):
            self.assertEqual(len(prepared), 3)
            rendezvous.wait(timeout=2)
            return chat_reply(messages[0]["content"].splitlines()[0], usage={"prompt_tokens": 55,
                              "prompt_tokens_details": {"cached_tokens": 0}}, _seconds=0.1)

        client.chat.side_effect = request
        with patch.object(smoke, "haystack", side_effect=prepare):
            report = smoke.check_concurrency(client, 10, 3)
        self.assertEqual(len(report["streams"]), 3)
        self.assertEqual(len({call.kwargs["cache_salt"] for call in client.chat.call_args_list}), 3)
        self.assertTrue(all(r["cached_tokens"] == 0 for r in report["streams"].values()))
        self.assertGreater(report["client_overlap_seconds"], 0)
        self.assertTrue(all(r["start_seconds"] < r["end_seconds"] for r in report["streams"].values()))

    def test_sampling_reports_failure_and_joins_worker(self):
        sampled = threading.Event()

        def sample(*args, **kwargs):
            sampled.set()
            raise subprocess.TimeoutExpired("fake", .1)

        with patch.object(smoke.shutil, "which", return_value="fake"), \
                patch.object(smoke.subprocess, "check_output", side_effect=sample), smoke.VramSampler("test") as sampler:
            self.assertTrue(sampled.wait(2))
        self.assertFalse(sampler.thread.is_alive())
        self.assertIsNone(sampler.peak)
        self.assertGreaterEqual(sampler.errors, 1)
        self.assertEqual(sampler.samples, 0)
