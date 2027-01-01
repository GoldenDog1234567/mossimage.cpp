"""Pascal attention choices from the server handshake through the studio form."""

import unittest
from unittest.mock import Mock

from .app import create_app
from .options import read_assets


class AttentionTests(unittest.TestCase):
    def setUp(self):
        assets = read_assets()
        assets["model"]["Base"] = "/models/base"
        self.devices = [dict(index=0, name="Pascal", supported=True, compute_capability="6.1")]
        self.values = dict(sampler=["euler"], scheduler=["moss"], tier=["reference", "high", "turbo"],
                           attention=["default", "exact", "q8_fp8", "q8_dp4a", "q8_dp4a_guarded"])
        self.jobs = Mock(idle_unload_seconds=0, hello={
            "version": "test", "capabilities": {}, "values": self.values, "probe": {"devices": self.devices},
        })
        self.jobs.enqueue.return_value = "task"
        self.client = create_app(assets, self.jobs, []).test_client()

    def submit(self, tier="high", **fields):
        return self.client.post("/api/jobs", headers={"X-Moss-WebUI": "1"},
                                data=dict(model="Base", prompt="a cat", tier=tier, **fields))

    def test_pascal_load_and_default(self):
        page = self.client.get("/").get_data(as_text=True)
        self.assertNotIn('value="q8_fp8"', page)
        self.assertIn('aria-describedby="attention-hint"', page)
        self.assertEqual(self.submit().status_code, 202)
        self.assertEqual(self.jobs.enqueue.call_args.args[1]["attention"], "default")
        for mode in ("q8_dp4a", "q8_dp4a_guarded"):
            self.assertIn(f'value="{mode}"', page)
            for tier in ("high", "turbo"):
                self.assertEqual(self.submit(tier, attention=mode).status_code, 202)
                self.assertEqual(self.jobs.enqueue.call_args.args[1]["attention"], mode)
            self.assertEqual(self.submit("reference", attention=mode).json["field"], "attention")

    def test_older_server(self):
        self.values["attention"].remove("q8_dp4a_guarded")
        page = self.client.get("/").get_data(as_text=True)
        self.assertIn('value="q8_dp4a"', page)
        self.assertNotIn("精度优先", page)
        self.assertEqual(self.submit(attention="q8_dp4a_guarded").status_code, 400)
        del self.values["attention"]
        self.assertEqual(self.submit(attention="q8_dp4a_guarded").status_code, 400)
        self.jobs.enqueue.assert_not_called()

    def test_device_filter_and_mixed_machine(self):
        self.devices[0]["compute_capability"] = "6.0"
        self.devices.append(dict(index=1, name="TX2", supported=False, compute_capability="6.2"))
        self.assertNotIn(b"q8_dp4a", self.client.get("/").data)
        self.assertEqual(self.submit(attention="q8_dp4a_guarded").status_code, 400)
        self.devices[0]["compute_capability"] = "8.9"
        self.devices[1]["supported"] = True
        self.assertIn(b'value="q8_fp8"', self.client.get("/").data)
        for mode in ("q8_dp4a", "q8_dp4a_guarded"):
            self.assertEqual(self.submit(attention=mode).json["field"], "device")
            self.assertEqual(self.submit(attention=mode, device="1").status_code, 202)
            self.assertEqual(self.jobs.enqueue.call_args.args[1]["device"], 1)
