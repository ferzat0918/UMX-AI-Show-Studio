"""Exercise real SDK decoders with a loopback SSE server. No model or lighting access."""

import asyncio
import importlib.util
import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from umx_show_studio.model_stream import InvalidOutput, StreamInterrupted, read_chat, read_responses
from umx_show_studio.job_progress import apply_event, begin_step

HAS_SDK = all(importlib.util.find_spec(name) for name in ("langgraph", "openai", "pydantic"))
if HAS_SDK:
    from pydantic import BaseModel
    from umx_show_studio import llm_utils as llm

    class Score(BaseModel):
        color: str


def completed(output=None):
    return {"type": "response.completed", "response": {
        "id": "resp_local", "object": "response", "status": "completed", "output": output or [],
    }}


def argument(text):
    return {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": text}


def chat(content, finish=None):
    return {"id": "chat-local", "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": content, "finish_reason": finish}]}


async def events(*items):
    for item in items:
        yield item


class DecoderTests(unittest.IsolatedAsyncioTestCase):
    async def test_never_return_complete_looking_json_on_truncation_failure_or_partial_status(self):
        for ending in [[], [{"type": "response.failed"}], [{"type": "response.incomplete"}],
                       [{"type": "response.completed", "response": {"status": "incomplete"}}],
                       [{"type": "error"}]]:
            with self.subTest(ending=ending), self.assertRaises(StreamInterrupted):
                await read_responses(events(argument('{"color":"bad"}'), *ending), lambda *_: None)
        with self.assertRaises(StreamInterrupted):
            await read_chat(events(chat({"content": '{"color":"bad"}'}, "length")), lambda *_: None)
        with self.assertRaises(StreamInterrupted):
            await read_chat(events(chat({"content": '{"color":"bad"}'})), lambda *_: None)
        with self.assertRaises(InvalidOutput):
            await read_responses(events(completed()), lambda *_: None)

    async def test_completed_item_precedes_deltas_and_preserves_chinese_text(self):
        tool = {"type": "function_call", "name": "submit_structured_output", "arguments": '{"color":"蓝"}'}
        for stream in (
            events(argument("invalid"), completed([tool])),
            events({"type": "response.output_item.done", "item": tool}, completed()),
            events({"type": "response.function_call_arguments.done", "arguments": tool["arguments"]}, completed()),
            events({"type": "response.output_text.done", "text": tool["arguments"]}, completed()),
        ):
            self.assertEqual(await read_responses(stream, lambda *_: None), tool["arguments"])

    async def test_chat_tool_and_chat_text_fallbacks(self):
        for chunks in (
            [chat({"tool_calls": [{"index": 0, "function": {"name": "submit_structured_output",
                                                           "arguments": '{"color":'}}]}),
             chat({"tool_calls": [{"index": 0, "function": {"arguments": '"red"}'}}]}, "tool_calls")],
            [chat({"content": '{"color":'}), chat({"content": '"red"}'}, "stop")],
        ):
            self.assertEqual(await read_chat(events(*chunks), lambda *_: None), '{"color":"red"}')


class ProgressTests(unittest.TestCase):
    def test_step_starts_before_result_parallel_jobs_and_revisions(self):
        job = {"logs": [], "completed_nodes": ["web_music_researcher"]}
        def launch(node):
            apply_event(job, "tasks", {"name": node, "input": {"private": "never-forward"}})
        launch("master_director")
        self.assertEqual(job["current_node"], "master_director")
        self.assertNotIn("master_director", job["completed_nodes"])
        apply_event(job, "updates", {"master_director": {"sections_to_reprogram": ["p1", "p2"]}})
        launch("program_section")
        start = job["progress"]["started_at"]
        launch("program_section")
        self.assertEqual(job["progress"]["started_at"], start)
        def stream(sid, phase, attempt=1):
            apply_event(job, "custom", dict(type="model", phase=phase, section_id=sid, model="m",
                                             attempt=attempt, started_at=time.time(), reason="示例", mode="tool"))
        stream("p1", "waiting")
        stream("p2", "waiting")
        stream("p2", "waiting", 2)
        stream("p2", "generating", 2)
        stream("p1", "done")
        self.assertEqual(list(job["progress"]["calls"]), ["p2"])
        self.assertEqual(job["model_retries"], 1)
        apply_event(job, "updates", {"program_section": {"section_programs": {"p1": {}}}})
        self.assertEqual(job["progress"]["sections_done"], 1)
        self.assertNotIn("program_section", job["completed_nodes"])
        stream("p2", "done", 2)
        apply_event(job, "updates", {"program_section": {"section_programs": {"p2": {}}}})
        self.assertIn("program_section", job["completed_nodes"])
        launch("compile_and_simulate")
        apply_event(job, "updates", {"compile_and_simulate": {"sections_to_reprogram": ["p2"]}})
        launch("program_section")
        self.assertNotIn("program_section", job["completed_nodes"])
        self.assertEqual(job["progress"]["sections_total"], 1)
        self.assertEqual(job["progress"]["sections_done"], 0)
        self.assertNotIn("never-forward", json.dumps(job))


class FakeGateway(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        if not self.server.replies:
            self.send_error(418)
            return
        reply = self.server.replies.pop(0)
        if isinstance(reply, int):
            self.send_error(reply)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for delay, event in reply:
            time.sleep(delay)
            try:
                line = "data: " + json.dumps(event) if event else ": keepalive"
                self.wfile.write((line + "\n\n").encode())
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return


@unittest.skipUnless(HAS_SDK, "requires Studio SDK")
class GatewayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeGateway)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        self.server.requests, self.server.replies, self.updates = [], [], []
        mock = patch.multiple(llm, LITELLM_BASE_URL=f"http://127.0.0.1:{self.server.server_port}/v1",
                              LITELLM_API_KEY="test-local", ENABLE_NATIVE_AUDIO_CONTEXT=True,
                              get_stream_writer=lambda: self.updates.append)
        mock.start()
        self.addCleanup(mock.stop)

    def call(self, **kwargs):
        return llm.invoke_structured(
            "gpt-6.3-astra", Score, "SECRET_PROMPT", "USER_REQUEST",
            reasoning_effort="max", audio_attachments=[{"label": "audio", "data_url": "PRIVATE_CLIP"}], **kwargs)

    def test_long_active_stream_outlives_read_timeout_and_exposes_only_counters(self):
        self.server.replies = [[
            (0, {"type": "response.created", "response": {"id": "resp_local", "status": "in_progress"}}),
            (0.11, {"type": "response.output_item.added", "output_index": 0,
                    "item": {"type": "reasoning", "id": "rs_test", "summary": []}}),
            (0.11, argument('{"color":')), (0.11, argument('"SECRET_BLUE"}')), (0.11, completed()),
        ]]
        answer = self.call(timeout=0.35, deadline=3)
        self.assertEqual(answer.color, "SECRET_BLUE")
        self.assertEqual(len(self.server.requests), 1)
        path, body = self.server.requests[0]
        self.assertEqual(path, "/v1/responses")
        self.assertTrue(body["stream"])
        self.assertEqual(body["reasoning"], {"effort": "max"})
        self.assertIn("PRIVATE_CLIP", str(body))
        self.assertIn("reasoning", [e["phase"] for e in self.updates])
        self.assertEqual(self.updates[-1]["phase"], "done")
        self.assertEqual(self.updates[-1]["output_chars"], len('{"color":"SECRET_BLUE"}'))
        self.assertNotRegex(str(self.updates), "SECRET|USER_REQUEST|PRIVATE_CLIP")

    def test_director_deadline_ends_even_busy_stream_and_does_not_replay_same_model(self):
        self.server.replies = [
            [(0.04, argument("x")) for _ in range(20)],
            [(0, argument('{"color":"fallback"}')), (0, completed())],
        ]
        self.assertEqual(self.call(timeout=2, deadline=0.32).color, "fallback")
        self.assertEqual([r["model"] for _, r in self.server.requests], ["gpt-6.3-astra", "gpt-6.2-astra"])
        self.assertNotIn("PRIVATE_CLIP", str(self.server.requests[-1]))
        self.assertEqual(self.updates[-1]["attempt"], 2)
        self.assertIn("达到单次请求时限", str(self.updates))

    def test_silent_timeout_does_not_wait_for_three_identical_attempts(self):
        self.server.replies = [[(0.75, argument("late"))], [(0, argument('{"color":"ok"}')), (0, completed())]]
        self.assertEqual(self.call(timeout=0.30).color, "ok")
        self.assertEqual(len(self.server.requests), 2)
        self.assertIn("等待模型数据超时", str(self.updates))

    def test_bad_tool_output_switches_to_json_without_losing_audio_or_effort(self):
        self.server.replies = [
            [(0, argument('{"wrong":"SECRET_BAD"}')), (0, completed())],
            [(0, {"type": "response.output_text.delta", "delta": '{"color":"green"}'}), (0, completed())],
        ]
        self.assertEqual(self.call().color, "green")
        retry = self.server.requests[1][1]
        self.assertNotIn("tools", retry)
        self.assertTrue(retry["stream"])
        self.assertIn("PRIVATE_CLIP", str(retry))
        self.assertNotIn("SECRET_BAD", str(self.updates))

    def test_eof_does_not_use_truncated_score_and_retries_once(self):
        self.server.replies = [[(0, argument('{"color":"bad"}'))],
                               [(0, argument('{"color":"new"}')), (0, completed())]]
        self.assertEqual(self.call().color, "new")
        self.assertEqual(len(self.server.requests), 2)
        self.assertEqual(self.updates[-1]["attempt"], 2)

    def test_all_fallbacks_stream_with_no_audio_sent_to_other_models(self):
        self.server.replies = [403, 403, [(0, chat({"content": '{"color":"green"}'}, "stop"))]]
        self.assertEqual(self.call(section_id="p2").color, "green")
        self.assertTrue(all(r["stream"] for _, r in self.server.requests))
        self.assertEqual(self.server.requests[-1][0], "/v1/chat/completions")
        self.assertNotIn("PRIVATE_CLIP", str(self.server.requests[1:]))
        self.assertEqual({e["section_id"] for e in self.updates}, {"p2"})


if __name__ == "__main__":
    unittest.main()
