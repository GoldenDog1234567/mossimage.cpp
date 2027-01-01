"""First-Block Cache settings from the studio form to the server request."""

import unittest
from unittest.mock import Mock

from .app import create_app
from .options import read_assets


class StepCacheTests(unittest.TestCase):
    def setUp(self):
        assets = read_assets()
        assets["model"]["Base"] = "/models/base"
        self.jobs = Mock(idle_unload_seconds=0, hello={
            "version": "test", "capabilities": {"accel": True, "step_cache_full_interval": True},
            "probe": {"devices": []},
            "values": {"sampler": ["euler"], "scheduler": ["moss"], "step_cache": ["off", "fbcache"]},
        })
        self.jobs.enqueue.return_value = "task"
        self.client = create_app(assets, self.jobs, []).test_client()

    def submit(self, **fields):
        return self.client.post("/api/jobs", headers={"X-Moss-WebUI": "1"},
                                data=dict(model="Base", prompt="a cat", **fields))

    def test_cache_interval(self):
        self.assertIn(b'name="step_cache_full_interval"', self.client.get("/").data)
        result = self.submit(step_cache="fbcache", step_cache_threshold="0.12", step_cache_full_interval="3")
        self.assertEqual(result.status_code, 202)
        gen = self.jobs.enqueue.call_args.args[2]
        self.assertEqual(gen["step_cache_full_interval"], 3)
        self.assertEqual(gen["step_cache_threshold"], 0.12)
        self.assertEqual(self.submit(step_cache_full_interval="3").status_code, 202)
        self.assertNotIn("step_cache_full_interval", self.jobs.enqueue.call_args.args[2])

    def test_invalid_interval_and_older_server(self):
        for value in ("-1", "1.5", "10001"):
            response = self.submit(step_cache="fbcache", step_cache_full_interval=value)
            self.assertEqual(response.status_code, 400)
            self.assertEqual(response.json["field"], "step_cache_full_interval")
        del self.jobs.hello["capabilities"]["step_cache_full_interval"]
        self.assertNotIn(b'name="step_cache_full_interval"', self.client.get("/").data)
        self.assertEqual(self.submit(step_cache="fbcache", step_cache_full_interval="2").status_code, 400)
        self.jobs.enqueue.assert_not_called()
        self.assertEqual(self.submit(step_cache="fbcache", step_cache_full_interval="0").status_code, 202)
        self.assertNotIn("step_cache_full_interval", self.jobs.enqueue.call_args.args[2])
