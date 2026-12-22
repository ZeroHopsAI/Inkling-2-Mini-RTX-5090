import io
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

from scripts import smoke


class CliTests(unittest.TestCase):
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
        usage = {"completion_tokens": 1024, "prompt_tokens_details": {"cached_tokens": 17}}
        events = (chunk({"role": "assistant"}), chunk({"reasoning_content": "thinking"}),
                  chunk({"content": "visible"}), chunk(finish="length"), {"usage": usage})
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
        for finish, count in [("stop", 1), ("length", 2)]:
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
                          '{"target":{"label":"delta"},"count":3,"enabled":true}'):
            with self.subTest(arguments=arguments):
                response = streamed_tool("record_probe", [arguments])
                with patch.object(smoke.urllib.request, "urlopen", return_value=response):
                    with self.assertRaisesRegex(AssertionError, "arguments|order"):
                        smoke.check_tools_nested_stream(self.client)

    def test_streamed_weather_rejects_wrong_unit(self):
        response = streamed_tool("get_weather", ['{"city":"Oslo","unit":"f"}'])
        with patch.object(smoke.urllib.request, "urlopen", return_value=response):
            with self.assertRaisesRegex(AssertionError, "arguments"):
                smoke.check_tools_stream(self.client)


class FunctionalTests(unittest.TestCase):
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

        def endpoint(request, **kwargs):
            body = json.loads(request.data)
            turns = body["messages"]
            sent.append(turns)
            code, = re.findall(r"vault access code is ([A-Z0-9-]+)\.", turns[0]["content"])
            return chat_body(chat_reply(code, usage={"prompt_tokens": 2400,
                "prompt_tokens_details": {"cached_tokens": 0 if len(sent) in (1, 3) else 1200}}))

        with patch.object(smoke.urllib.request, "urlopen", side_effect=endpoint):
            with patch.object(sys, "argv", ["smoke.py", "--checks", "cache_history_edit"]), patch("sys.stdout", new_callable=io.StringIO) as out:
                with self.assertRaises(SystemExit) as exit_status:
                    smoke.main()
        self.assertEqual(exit_status.exception.code, 0, out.getvalue())
        self.assertIn("PASS cache_history_edit", out.getvalue())
        first, repeat, edited, rerepeat, restored = sent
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

    def test_cache_history_edit_rejects_stale_answers_and_missing_hits(self):
        for stale, no_hit in ((True, False), (False, True)):
            with self.subTest(stale=stale, no_hit=no_hit):
                client = Mock(spec=smoke.Client)
                original = []

                def endpoint(messages, **kwargs):
                    code, = re.findall(r"vault access code is ([A-Z0-9-]+)\.", messages[0]["content"])
                    if not original:
                        original.append(code)
                    hit = 0 if no_hit else 1200
                    return chat_reply(original[0] if stale else code, usage={"prompt_tokens": 2400,
                        "prompt_tokens_details": {"cached_tokens": hit}})

                client.chat.side_effect = endpoint
                with self.assertRaisesRegex(AssertionError, "visible answer" if stale else "cache hit"):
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
            client.chat.side_effect = replies
            if expected_error:
                with self.assertRaisesRegex(AssertionError, expected_error):
                    smoke.check_tool_replay(client)
            else:
                result = smoke.check_tool_replay(client)
                self.assertEqual(result["replay"]["cached_tokens"], hit)
                first, required, named, repeat = client.chat.call_args_list
                self.assertEqual(first, repeat)
                self.assertEqual(first.kwargs["tool_choice"], "auto")
                self.assertEqual(required.kwargs["tool_choice"], "required")
                self.assertEqual(named.kwargs["tool_choice"]["function"]["name"], "get_weather")
                self.assertEqual(len({call.kwargs["cache_salt"] for call in client.chat.call_args_list}), 1)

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
