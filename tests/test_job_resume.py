"""Check one-shot maintenance recovery with a real SQLite LangGraph, no network."""

import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
HAS_RUNTIME = all(importlib.util.find_spec(name) for name in ("langgraph", "openai", "fastapi", "multipart"))
JOB = "show_20261216_000000_abcdef"
OLD = "show_20261210_000000_abcdef"


@unittest.skipUnless(HAS_RUNTIME, "requires Studio runtime")
class JobResumeTests(unittest.TestCase):
    def setUp(self):
        # Load the shared HTTP types before patch.dict restores sys.modules.
        # Otherwise the cached titan_client can retain a second HTTPException class.
        from fastapi import HTTPException
        from langgraph.checkpoint.sqlite import SqliteSaver
        from langgraph.graph import StateGraph, START, END
        from langgraph.types import Send
        from umx_show_studio.state import ShowProjectState
        from umx_show_studio import llm_utils as llm
        import sqlite3

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        directory = root / JOB
        directory.mkdir()
        audio = directory / "input_audio.mp3"
        audio.write_bytes(b"fake")
        self.invocations = []
        self.gate, self.active = threading.Event(), threading.Event()
        self.addCleanup(self.gate.set)

        def research(state):
            self.invocations.append("research")
            return {"cultural_dossier": {"genre_primary": "TEST"}}

        def director(state):
            self.invocations.append("director")
            self.assertEqual(state["cultural_dossier"]["genre_primary"], "TEST")
            progress = llm._Progress("", 1800, 1800)
            progress.start("gpt-6.3-astra", "tool", "max", "")
            progress.tick("reasoning", 0)
            self.active.set()
            if not self.gate.wait(8):
                raise RuntimeError("test runner did not release the model")
            progress.finish("done")
            return {"sections_to_reprogram": ["a", "b"]}

        def section(s):
            return {"section_programs": {s["id"]: {"ok": True}}}

        def package(state):
            self.assertEqual(set(state["section_programs"]), {"a", "b"})
            return {"package_manifest": {"artifacts": {"video": "mock"}}}

        builder = StateGraph(ShowProjectState)
        builder.add_node("web_music_researcher", research)
        builder.add_node("master_director", director)
        builder.add_node("program_section", section)
        builder.add_node("package_show", package)
        builder.add_edge(START, "web_music_researcher")
        builder.add_edge("web_music_researcher", "master_director")
        builder.add_conditional_edges("master_director", lambda s: [
            Send("program_section", {"id": k}) for k in s["sections_to_reprogram"]
        ], ["program_section"])
        builder.add_edge("program_section", "package_show")
        builder.add_edge("package_show", END)

        db = root / "test.sqlite"
        with SqliteSaver.from_conn_string(str(db)) as saver:
            initial = builder.compile(checkpointer=saver)
            initial.invoke({"job_id": JOB, "output_dir": str(directory), "audio_path": str(audio)},
                           {"configurable": {"thread_id": JOB}}, interrupt_before=["master_director"])
        conn = sqlite3.connect(str(db), check_same_thread=False)
        self.addCleanup(conn.close)
        self.graph = builder.compile(checkpointer=SqliteSaver(conn))
        for job_id in (JOB, OLD):
            d = root / job_id
            d.mkdir(exist_ok=True)
            rec = {"job_id": job_id, "status": "running", "current_node": "web_music_researcher",
                   "completed_nodes": ["web_music_researcher"], "logs": []}
            if job_id == JOB:
                rec["resume_on_start"] = True
            (d / "job_status.json").write_text(json.dumps(rec), encoding="utf-8")
        cfg = SimpleNamespace(JOBS_DIR=root, WEB_DIR=root / "web", CONTEXT_DIR=root / "context",
                              STUDIO_LAN_URL="http://studio.invalid", LIVE_AGENT_URL="http://player.invalid")
        spec = importlib.util.spec_from_file_location("umx_show_studio.resume_test", ROOT / "src/umx_show_studio/api.py")
        self.api = importlib.util.module_from_spec(spec)
        self.selected_graphs = []

        def build_show_studio_graph(*, legacy=False):
            self.selected_graphs.append(legacy)
            return self.graph

        with patch.dict(sys.modules, {
            "umx_show_studio.config": cfg,
            "umx_show_studio.graph": SimpleNamespace(build_show_studio_graph=build_show_studio_graph),
            "umx_show_studio.renderer": SimpleNamespace(render_ceiling_show=None),
        }):
            spec.loader.exec_module(self.api)
        self.assertIs(self.api.titan_client.HTTPException, HTTPException)

    def test_resumes_only_marked_job_once_and_streams_during_node(self):
        import time
        api = self.api
        self.assertEqual(api.get_job(OLD)["status"], "interrupted")
        api._resume_marked_jobs()
        api._resume_marked_jobs()
        self.assertTrue(self.active.wait(3))
        try:
            for _ in range(100):
                live = api.get_job(JOB)
                if live.get("progress", {}).get("calls", {}).get("main", {}).get("phase") == "reasoning":
                    break
                time.sleep(0.02)
            self.assertEqual(live["current_node"], "master_director")
            self.assertEqual(live["progress"]["calls"]["main"]["phase"], "reasoning")
            self.assertNotIn("master_director", live["completed_nodes"])
            self.assertNotIn("resume_on_start", live)
        finally:
            self.gate.set()
        for _ in range(100):
            final = api.get_job(JOB)
            if final["status"] != "running":
                break
            time.sleep(0.02)
        self.assertEqual(final["status"], "completed", final.get("error"))
        self.assertEqual(self.selected_graphs, [False, True])
        self.assertEqual(final["artifacts"], {"video": "mock"})
        self.assertEqual(self.invocations, ["research", "director"])
        self.assertEqual(final["completed_nodes"], [
            "web_music_researcher", "master_director", "program_section", "package_show"])
        self.assertNotIn("progress", final)
        self.assertEqual(live["progress"]["calls"]["main"]["phase"], "reasoning")

    def test_missing_checkpoint_cannot_restart_or_claim_success(self):
        self.api._run_job_thread(OLD, None, self.api.JOBS_DIR / OLD)
        self.assertEqual(self.api.get_job(OLD)["status"], "failed")
        self.assertEqual(self.invocations, ["research"])


if __name__ == "__main__":
    unittest.main()
