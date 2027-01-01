"""Run from the WebUI's parent: python -B -m unittest webui.test_memory."""

from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from .app import create_app
from .jobs import JobQueue, ServerRejected, ServerStopped, TERMINAL


class FakeServer:
    def __init__(self, executable):
        self.process = self
        self.calls = []
        self.messages = Queue()
        self.started = Event()
        self.unloading = Event()
        self.resume = Event()
        self.resume.set()
        self.reject = False
        self.load_failure_state = None

    def poll(self):
        return None

    def call(self, method, params):
        self.calls.append(method)
        if method == "hello":
            return {"protocol_version": 2, "version": "test", "capabilities": {"model_cache": True},
                    "probe": {"devices": [{"index": 1, "name": "Test GPU"}]}}
        if method == "load" and self.load_failure_state:
            raise ServerRejected("load rejected")
        if method == "status":
            return {"state": self.load_failure_state}
        if method == "unload":
            self.unloading.set()
            if not self.resume.wait(5) or self.reject:
                raise ServerRejected("busy")
            return {"unloaded": True}

    def send(self, method, params, request_id):
        self.calls.append(method)
        if method == "generate":
            self.messages.put({"id": request_id, "result": {"accepted": True}})
            self.started.set()

    def receive(self, deadline):
        return self.messages.get(timeout=5)

    def disconnect(self):
        self.resume.set()

    def close(self):
        self.disconnect()


class MemoryTests(unittest.TestCase):
    def start(self, timeout=0):
        patcher = patch(f"{JobQueue.__module__}.MossServer", FakeServer)
        patcher.start()
        self.addCleanup(patcher.stop)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.queue = JobQueue("fake", base, base / "output", base, timeout)
        self.addCleanup(self.queue.close)
        self.server = self.queue.server
        self.client = create_app({}, self.queue, []).test_client()

    def enqueue(self, model="Base"):
        return self.queue.enqueue(model, {"model": model}, dict(prompt="apple", width=256, height=256, steps=1), 0, [])

    def finish(self, task):
        self.server.messages.put({"id": task, "event": "done", "status": "cancelled"})
        with self.queue.changed:
            self.assertTrue(self.queue.changed.wait_for(lambda: self.queue.jobs[task].view["status"] in TERMINAL, 5))
            self.assertEqual(self.queue.jobs[task].view["status"], "cancelled")

    def release(self):
        return self.client.post("/api/release", headers={"X-Moss-WebUI": "1"})

    def test_cache_is_a_read_only_snapshot_during_generation(self):
        self.start()
        task = self.enqueue()
        self.assertTrue(self.server.started.wait(5))
        client = create_app({"dit_file": {"Base UNet": "/private/dit.sft"}}, self.queue, []).test_client()
        row = dict(kind="dit", path="/private/dit.sft", host_bytes=2048, vram_bytes=1024, total_blocks=42,
                   resident_blocks=7, stream_source="host", adapters=[r"D:\private\style.sft"])
        state = dict(state="generating", model="/private/Base", device=1, model_cache_phase="denoise",
                     model_cache=[row], generating_id=task)
        with patch.object(self.server, "call", return_value=state) as call:
            response = client.get("/api/model-cache")
            call.assert_called_once_with("status", {"model_cache": True})
        self.assertNotIn(b"private", response.data)
        self.assertNotIn(task.encode(), response.data)
        self.assertEqual(response.json, dict(state="generating", phase="denoise", model="Base", device="Test GPU",
            device_index=1, models=[dict(kind="dit", name="Base UNet", host_bytes=2048, vram_bytes=1024,
                total_blocks=42, resident_blocks=7, stream_source="host", adapters=["style.sft"])]))
        self.assertEqual(self.queue.snapshot()[0]["status"], "running")
        self.finish(task)

    def test_cache_unsupported_unavailable_and_empty_are_distinct(self):
        self.start()
        with patch.dict(self.queue.hello["capabilities"], clear=True):
            self.assertEqual(self.client.get("/api/model-cache").status_code, 501)
            self.assertEqual(self.server.calls, ["hello"])
        for exc in (ServerStopped, ServerRejected):
            with patch.object(self.server, "call", side_effect=exc("/private/file")):
                reply = self.client.get("/api/model-cache")
                self.assertEqual(reply.status_code, 503)
                self.assertNotIn(b"private", reply.data)
        for state, rows in (("generating", None), ("unloaded", [])):
            with patch.object(self.server, "call", return_value=dict(state=state, model_cache=rows)):
                self.assertEqual(self.client.get("/api/model-cache").json["models"], rows)

    def test_release_guard_retry_and_reload(self):
        self.start()
        self.assertEqual(self.client.post("/api/release").status_code, 403)
        self.assertFalse(self.release().json["unloaded"])
        first = self.enqueue()
        self.assertTrue(self.server.started.wait(5))
        second = self.enqueue()
        self.queue.cancel(first)
        self.assertEqual(self.release().status_code, 409)
        self.finish(first)
        self.finish(second)
        self.assertEqual(self.server.calls.count("load"), 1)
        self.assertNotIn("unload", self.server.calls)
        self.server.reject = True
        self.assertEqual(self.release().status_code, 503)
        self.server.reject = False
        self.assertTrue(self.release().json["unloaded"])
        self.assertFalse(self.release().json["unloaded"])
        self.finish(self.enqueue())
        self.assertEqual(self.server.calls[-3:], ["unload", "load", "generate"])
        self.assertEqual(len(self.queue.snapshot()), 3)

    def test_job_arriving_during_idle_unload_waits_then_loads(self):
        self.start(0.05)
        self.server.resume.clear()
        self.finish(self.enqueue())
        self.assertTrue(self.server.unloading.wait(5))
        self.assertEqual(self.queue.model_cache(), {"state": "releasing", "model_cache": None})
        self.assertIn('"releasing"', next(event for event in self.queue.events() if event.startswith("event: memory")))
        second = self.enqueue()
        self.assertEqual(self.queue.snapshot()[-1]["status"], "queued")
        self.assertEqual(self.release().status_code, 409)
        self.server.resume.set()
        self.finish(second)
        self.assertEqual(self.server.calls[:6], ["hello", "load", "generate", "unload", "load", "generate"])

    def test_rejected_idle_unload_retries_without_another_job(self):
        self.start(0.05)
        self.server.reject = True
        self.finish(self.enqueue())
        with self.queue.changed:
            self.assertTrue(self.queue.changed.wait_for(lambda: self.queue._memory_state() == "error", 5))
            self.server.reject = False
            self.assertTrue(self.queue.changed.wait_for(lambda: self.queue._memory_state() == "released", 5))
        self.assertIsNone(self.queue.loaded)
        self.assertGreaterEqual(self.server.calls.count("unload"), 2)

    def test_failed_switch_only_releases_an_engine_that_survived(self):
        self.start()
        for state in ("idle", "unloaded"):
            self.finish(self.enqueue())
            self.server.load_failure_state = state
            task = self.enqueue("Other")
            with self.queue.changed:
                self.assertTrue(self.queue.changed.wait_for(lambda: self.queue.jobs[task].view["status"] == "error", 5))
            self.server.load_failure_state = None
            self.assertEqual(self.release().json["unloaded"], state == "idle")
        self.assertEqual(self.server.calls.count("unload"), 1)

    def test_disconnected_unload_reconnects_on_next_job(self):
        self.start()
        self.finish(self.enqueue())
        with patch.object(self.server, "call", side_effect=ServerStopped("disconnected")), self.assertLogs(level="ERROR"):
            self.assertEqual(self.release().status_code, 503)
        self.assertIsNone(self.queue.server)
        task = self.enqueue()
        with self.queue.changed:
            self.assertTrue(self.queue.changed.wait_for(lambda: self.queue.jobs[task].view["status"] == "running", 5))
        self.assertIsNot(self.queue.server, self.server)
        self.server = self.queue.server
        self.assertEqual(self.server.calls, ["hello", "load", "generate"])
        self.finish(task)
