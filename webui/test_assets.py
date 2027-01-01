"""Refresh isolation, stable choices and catalog updates across browsers."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from unittest.mock import patch

from .app import create_app
from .jobs import JobQueue, ServerStopped
from .options import read_assets
from .scan import AssetScan
from .test_memory import FakeServer


class AssetTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.roots = [self.base / name for name in ("one", "two")]
        for root in self.roots:
            root.mkdir()
        self.config = self.base / "models.json"
        self.configure()
        with patch(f"{JobQueue.__module__}.MossServer", FakeServer):
            self.jobs = JobQueue("fake", self.base, self.base / "output", self.base)
        self.addCleanup(self.jobs.close)
        self.jobs.hello["capabilities"].update(model_files=True, lora=True)
        self.jobs.hello["values"] = {"sampler": ["euler"], "scheduler": ["moss"]}
        inspect = patch(f"{AssetScan.__module__}.weight_field", side_effect=lambda server, path: path.read_text())
        self.inspect = inspect.start()
        self.addCleanup(inspect.stop)

    def configure(self, **fields):
        self.config.write_text(json.dumps(dict(model={"Base": "."}, **fields)))

    def start(self, roots=None):
        assets = read_assets(self.config)
        self.scan = AssetScan(assets, self.roots if roots is None else roots, self.jobs, self.config)
        self.scan.start()
        self.scan.join()
        self.client = create_app(assets, self.jobs, [], self.scan).test_client()

    def refresh(self, kind="unets"):
        return self.client.post(f"/api/{kind}/refresh", headers={"X-Moss-WebUI": "1"})

    def test_field_only_and_two_event_streams(self):
        self.start()
        streams = [self.jobs.events(self.scan) for _ in range(2)]

        def names(stream):
            event = next(e for e in stream if e.startswith("event: assets"))
            return json.loads(event.split("data: ")[1])["names"]

        for stream in streams:
            self.assertEqual(names(stream)["dit_file"], [])
        for field in ("dit_file", "lora", "vae_file"):
            (self.roots[0] / f"{field}.sft").write_text(field)
        self.assertEqual(self.refresh().json, {"unets": ["dit_file.sft"], "errors": 0})
        for stream in streams:
            self.assertEqual(names(stream), {"dit_file": ["dit_file.sft"]})
        self.assertFalse(self.scan.snapshot[0]["lora"])
        self.assertEqual(self.refresh("loras").json, {"loras": ["lora.sft"], "errors": 0})
        self.assertEqual(self.inspect.call_count, 3)  # shared index, no redundant inspection
        self.assertFalse(self.scan.snapshot[0]["vae_file"])
        self.assertEqual(names(self.jobs.events(self.scan))["dit_file"], ["dit_file.sft"])

    def test_missing_unet_never_switches_to_namesake(self):
        first, second = [root / "model.sft" for root in self.roots]
        first.write_text("dit_file")
        self.start()
        first.write_text("unsupported")
        second.write_text("dit_file")
        self.assertEqual(self.refresh().json["unets"], ["model.sft (2)"])
        reply = self.client.post("/api/jobs", data=dict(model="Base", dit_file="model.sft", prompt="test"),
                                 headers={"X-Moss-WebUI": "1"})
        self.assertEqual((reply.status_code, reply.json["field"]), (400, "dit_file"))
        first.write_text("dit_file")
        self.assertEqual(self.refresh().json["unets"], ["model.sft", "model.sft (2)"])
        self.assertEqual(self.scan.snapshot[0]["dit_file"]["model.sft"], str(first))

    def test_retargeted_config_alias_and_broken_config(self):
        for name in ("old", "new"):
            (self.base / name).touch()
        self.configure(dit_file={"choice": "old"})
        self.start(roots=[])
        self.configure(dit_file={"choice": "new"}, vae_file={"ignored": "absent"})
        for _ in range(2):
            self.assertEqual(self.refresh().json["unets"], ["choice (2)"])
        self.config.write_text("{")
        with self.assertLogs(level="ERROR"):
            self.assertEqual(self.refresh().status_code, 503)
        self.assertEqual(self.scan.snapshot[0]["dit_file"], {"choice (2)": str(self.base / "new")})
        self.configure(dit_file={"choice": "old"})
        self.assertEqual(self.refresh().json["unets"], ["choice"])

    def test_mutual_exclusion_failure_and_retry(self):
        self.start()
        self.assertEqual(self.client.post("/api/unets/refresh").status_code, 403)
        with patch.dict(self.jobs.hello["capabilities"], model_files=False):
            self.assertEqual(self.refresh().status_code, 400)
        (self.roots[0] / "new.sft").write_text("dit_file")
        started, resume = Event(), Event()

        def blocked(server, path):
            started.set()
            resume.wait(5)
            return "dit_file"

        self.inspect.side_effect = blocked
        worker = Thread(target=self.scan.refresh, args=("dit_file",))
        worker.start()
        try:
            self.assertTrue(started.wait(5))
            self.assertEqual(self.refresh().status_code, 409)
            self.assertEqual(self.refresh("loras").status_code, 409)
            self.assertEqual(self.client.get("/api/jobs").json, [])
        finally:
            resume.set()
            worker.join()
        original = self.scan.snapshot
        with patch("os.scandir", side_effect=PermissionError("private")), self.assertLogs(level="ERROR"):
            self.assertEqual(self.refresh().status_code, 503)
        (self.roots[0] / "more.sft").write_text("dit_file")
        self.inspect.side_effect = ServerStopped("lost engine")
        with self.assertLogs(level="ERROR"):
            self.assertEqual(self.refresh().status_code, 503)
        self.assertIs(self.scan.snapshot, original)
        self.inspect.side_effect = PermissionError("unreadable file")
        with self.assertLogs(level="WARNING"):
            self.assertEqual(self.refresh().json, {"unets": ["new.sft"], "errors": 1})
        self.inspect.side_effect = blocked
        self.assertEqual(self.refresh().json["unets"], ["more.sft", "new.sft"])
