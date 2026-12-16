"""Exercise real SDK decoders with a loopback SSE server. No model or lighting access."""

import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from umx_show_studio.model_stream import InvalidOutput, StreamInterrupted, read_chat, read_program, read_responses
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
    async def test_lookups_preserve_ids_order_and_only_completed_opaque_items(self):
        first = {"type": "function_call", "call_id": "call_a", "name": "lookup_music", "arguments": ""}
        second = {**first, "call_id": "call_b", "arguments": '{"view":"bars"}'}
        reason = {"type": "reasoning", "id": "rs_test", "encrypted_content": "KEEP", "summary": []}
        stream = [
            {"type": "response.output_item.added", "output_index": 0,
             "item": {**reason, "encrypted_content": "PARTIAL"}},
            {"type": "response.output_item.done", "output_index": 0, "item": reason},
            {"type": "response.output_item.added", "output_index": 1, "item": first},
            argument('{"view":'),
            {"type": "response.output_item.done", "output_index": 2, "item": second},
            argument('"frames"}'),
        ]
        updates = []
        result = await read_program(events(*stream, completed()), lambda *args: updates.append(args),
                                    tool_name="lookup_music")
        self.assertEqual(result.items, [reason, {**first, "arguments": '{"view":"frames"}'}, second])
        self.assertEqual(result.calls, result.items[1:])
        self.assertEqual(result.text, "")
        self.assertNotRegex(str(updates), "KEEP|PARTIAL|frames|bars|call_a")
        self.assertIn(("lookup", 0), updates)

    async def test_incomplete_unknown_or_ambiguous_lookup_is_never_executed(self):
        tool = {"type": "function_call", "name": "lookup_music", "call_id": "call_1", "arguments": "{}"}
        done = {"type": "response.output_item.done", "item": tool}
        incomplete = {"type": "response.incomplete", "response": {"status": "incomplete",
                      "incomplete_details": {"reason": "max_output_tokens"}}}
        cases = [[done], [done, incomplete], [completed([tool, tool])],
                 [completed([{**tool, "call_id": ""}])], [completed([{**tool, "name": "other"}])],
                 [completed([{**tool, "status": "incomplete"}])]]
        for case in cases:
            with self.subTest(case=case), self.assertRaises((InvalidOutput, StreamInterrupted)):
                await read_program(events(*case), lambda *_: None, tool_name="lookup_music")
        with self.assertRaises(InvalidOutput):
            await read_program(events(done, completed()), lambda *_: None)

    async def test_terminal_output_and_done_do_not_duplicate_code_or_lookups(self):
        tool = {"type": "function_call", "name": "lookup_music", "call_id": "call_1", "arguments": "{}"}
        message = {"type": "message", "phase": "final_answer", "content": [{"type": "output_text", "text": "OK"}]}
        for item in (tool, message):
            result = await read_program(events({"type": "response.output_item.done", "output_index": 1, "item": item},
                                               completed([item])), lambda *_: None, tool_name="lookup_music")
            self.assertEqual(len(result.items), 1)
            self.assertEqual(result.text, "OK" if item is message else "")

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

    @unittest.skipUnless(importlib.util.find_spec("moderngl"), "requires Studio graph")
    def test_19_sections_end_to_end_use_same_stream_and_report_max_three_slots(self):
        from langgraph.config import get_stream_writer
        from umx_show_studio import graph
        from umx_show_studio.nodes import master_director, music_researcher, section_programmer, compiler_and_critic

        ids = [f"sec_{i:02}" for i in range(19)]
        acoustic = {"duration_sec": 19, "bpm": 120, "sections": [
            dict(section_id=sid, role="outro", start_sec=i, end_sec=i + 1, start_bar=i, end_bar=i + 1,
                 energy_mean=0.3, riser_slope=0, kick_density_hz=0, snare_density_hz=0, vocal_energy=0,
                 active_stems=["piano_synth"]) for i, sid in enumerate(ids)
        ]}
        research = dict(genre_primary="test", genre_substyle="test", emotional_core="test", emotional_arc="test")
        direction = dict(director_thesis="instrumental", palettes=[], section_contracts=[
            dict(section_id=sid, ceiling_hero_plan="A", front_wall_plan="B", rear_wall_and_coves_plan="C",
                 single_rhythm_authority="piano", palette_name="test", primary_rgb=[1,0,0], secondary_rgb=[0,1,0],
                 accent_rgb=[0,0,1], target_spatial_coverage_pct=50, target_active_peak_luma=0.9,
                 active_membrane_zones=["Z1"], spatial_motion_direction="forward") for sid in ids
        ])
        program = dict(section_id="to_be_assigned", ceiling_glsl="A", front_wall_glsl="B",
                       rear_wall_glsl="C", cove_aux_glsl="D")
        review = dict(overall_passed=True, overall_score=9, summary="ok")
        for data in [research, direction, *([program] * len(ids)), review]:
            raw = json.dumps(data)
            self.server.replies.append([(0, argument(raw[:10])), (0.02, argument(raw[10:])), (0, completed())])

        job = {"logs": []}
        seen, slots, steps = set(), [], []
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(llm, "get_stream_writer", get_stream_writer),
            patch.multiple(
                graph, acoustic_mir_node=lambda _: {"acoustic": acoustic},
                identify_and_lyrics_node=lambda _: {"song_identity": {}},
                compile_and_simulate_node=lambda _: {"compile_errors": {}},
                package_show_node=lambda _: {"package_manifest": {"artifacts": {"ok": True}}},
            ),
            patch.object(master_director, "_load_ceiling_context", return_value=({}, "")),
            patch.object(music_researcher, "get_full_track_audio_attachment", return_value=[{"data_url": "FULL"}]),
            patch.object(master_director, "get_membrane_audio_attachments", return_value=[{"data_url": "INST"}]),
            patch.object(section_programmer, "get_membrane_audio_attachments",
                         return_value=[{"data_url": "INST"}, {"data_url": "SLICE"}]),
            patch.object(compiler_and_critic, "get_membrane_audio_attachments", return_value=[{"data_url": "INST"}]),
        ):
            workflow = graph.build_show_studio_graph(Path(tmp) / "test.sqlite", legacy=True)
            try:
                for mode, event in workflow.stream(
                    {"job_id": "test", "output_dir": tmp}, config={"configurable": {"thread_id": "test"}},
                    stream_mode=["tasks", "updates", "custom"], durability="sync",
                ):
                    apply_event(job, mode, event)
                    if mode == "custom":
                        steps.append(job["current_node"])
                        if job["current_node"] == "master_director":
                            self.assertEqual(event["deadline_sec"], 1800)
                        if event["section_id"]:
                            seen.add(event["section_id"])
                            slots.append(len(job["progress"]["calls"]))
            finally:
                workflow.checkpointer.conn.close()
        self.assertEqual(set(steps), {"web_music_researcher", "master_director", "program_section", "aesthetic_critic"})
        self.assertEqual(seen, set(ids))
        self.assertEqual(max(slots), 3)
        self.assertEqual(job["artifacts"], {"ok": True})
        self.assertEqual(len(job["completed_nodes"]), 8)
        self.assertEqual(len(self.server.requests), 22)
        for i, (_, body) in enumerate(self.server.requests):
            self.assertEqual(body["reasoning"]["effort"], "max")
            self.assertTrue(body["stream"])
            clips = [part["audio_url"] for part in body["input"][1]["content"] if part["type"] == "input_audio"]
            self.assertEqual(clips, ["FULL"] if i == 0 else ["INST"] if i in (1, 21) else ["INST", "SLICE"])

    def test_whole_program_long_turn_does_not_downgrade_or_expire_while_active(self):
        self.server.replies = [[
            (0, {"type": "response.created", "response": {"id": "test", "status": "in_progress"}}),
            (0.11, {"type": "response.output_item.added", "item": {"type": "reasoning", "summary": []}}),
            (0.11, {"type": "response.output_text.delta", "delta": "SECRET_PROGRAM"}),
            (0.11, {"type": "response.output_text.delta", "delta": " END"}), (0.11, completed()),
        ]]
        reply = llm.invoke_program("gpt-6.3-astra", "SECRET_SYSTEM", "SECRET_CONTEXT", "SECRET_AUDIO",
                                   [], idle_timeout=0.35)
        self.assertEqual((reply.text, reply.more, reply.usage), ("SECRET_PROGRAM END", False, {}))
        self.assertEqual(reply.items, [{"role": "assistant", "content": reply.text}])
        self.assertEqual(len(self.server.requests), 1)
        path, body = self.server.requests[0]
        self.assertEqual(path, "/v1/responses")
        self.assertEqual(body["reasoning"], {"effort": "max"})
        self.assertFalse(body["store"])
        self.assertTrue(body["stream"])
        self.assertNotIn("max_output_tokens", body)
        self.assertNotIn("tools", body)
        self.assertNotIn("SECRET", str(self.updates))
        self.assertIsNone(self.updates[-1]["deadline_sec"])
        self.assertEqual(self.updates[-1]["output_chars"], 18)

    def test_whole_song_large_input_preserves_every_character_and_attachment(self):
        # Exercise the actual SDK and decoder without sending a payload to any external model.
        text = "BEGIN" + ("001125255" * 310_000) + "END"
        audio = "data:audio/mpeg;base64," + ("YXNk" * 250_000)
        self.server.replies = [[(0, {"type": "response.output_text.delta", "delta": "ok"}), (0, completed())]]
        llm.invoke_program("gpt-6.3-astra", "system", text, audio, [])
        self.assertEqual(len(self.server.requests), 1)
        messages = self.server.requests[0][1]["input"]
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        clip, payload = messages[1]["content"]
        self.assertTrue(clip["audio_url"] == audio)
        self.assertTrue(payload["text"] == text)
        self.assertNotRegex(str(self.updates), "BEGIN|base64")

    def test_whole_program_only_explicit_length_stop_is_continuable(self):
        delta = {"type": "response.output_text.delta", "delta": "vec3 renderShow("}
        incomplete = {"type": "response.incomplete", "response": {"id": "r1", "status": "incomplete",
                      "incomplete_details": {"reason": "max_output_tokens"}}}
        self.server.replies = [[(0, delta), (0, incomplete)], [(0, delta)], 413, [
            (0, {"type": "response.failed", "response": {"id": "r1", "status": "failed",
                                                         "error": {"code": "context_length_exceeded"}}})]]
        def invoke():
            return llm.invoke_program("gpt-6.3-astra", "sys", "text", "clip", [])
        partial = invoke()
        self.assertEqual((partial.text, partial.more, partial.usage), ("vec3 renderShow(", True, {}))
        for expected in ["连接中断", "请求大小", "上下文容量"]:
            with self.assertRaisesRegex(RuntimeError, expected):
                invoke()
        self.assertEqual(len(self.server.requests), 4)
        self.assertTrue(all("clip" in str(body) for _, body in self.server.requests))

    def test_all_fallbacks_stream_with_no_audio_sent_to_other_models(self):
        self.server.replies = [403, 403, [(0, chat({"content": '{"color":"green"}'}, "stop"))]]
        self.assertEqual(self.call(section_id="p2").color, "green")
        self.assertTrue(all(r["stream"] for _, r in self.server.requests))
        self.assertEqual(self.server.requests[-1][0], "/v1/chat/completions")
        self.assertNotIn("PRIVATE_CLIP", str(self.server.requests[1:]))
        self.assertEqual({e["section_id"] for e in self.updates}, {"p2"})


if __name__ == "__main__":
    unittest.main()
