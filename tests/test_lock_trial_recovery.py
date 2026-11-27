"""Trial-lock error handling: saved locks survive computation failures."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import create_app  # noqa: E402
import continuity  # noqa: E402


class TrialLockRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test.db")
        self.app = create_app(
            {"TESTING": True, "DATABASE_PATH": self.db_path, "SECRET_KEY": "test"}
        )
        self.client = self.app.test_client()
        self._build_gap_film()

    def tearDown(self):
        self.tmpdir.cleanup()

    def post(self, url, data=None, follow_redirects=False):
        return self.client.post(url, data=data or {}, follow_redirects=follow_redirects)

    def analysis(self):
        return json.loads(self.client.get("/api/analysis").data)

    def _build_gap_film(self):
        self.client.post(
            "/props", data={"name": "杯子", "states": "满, 半, 空"}
        )
        for title in ("开场", "空镜", "特写"):
            self.client.post("/shots", data={"title": title})
        rows = [
            ("/shots/1/takes", "A", "满", "半"),
            ("/shots/1/takes", "B", "满", "空"),
            ("/shots/2/takes", "A 空镜", None, None),
            ("/shots/2/takes", "B 空镜", None, None),
            ("/shots/3/takes", "A", "半", "空"),
            ("/shots/3/takes", "B", "满", "半"),
        ]
        for url, label, entry, exit_state in rows:
            data = {"label": label}
            if entry is not None:
                data.update(
                    prop_1_present="on",
                    prop_1_entry=entry,
                    prop_1_exit=exit_state,
                )
            self.client.post(url, data=data)

    def test_trial_error_keeps_saved_lock_and_prompts_retry(self):
        # A previously saved, valid lock: shot 2 take A = id 3.
        self.post("/takes/3/toggle-lock")
        self.assertEqual(self.analysis()["shots"][1]["locked_take_ids"], [3])
        before = json.dumps(self.analysis(), sort_keys=True, ensure_ascii=False)

        # Trial-lock take 1 while the solver blows up: must not 500.
        with mock.patch("app.analyze", side_effect=RuntimeError("boom")):
            response = self.post("/takes/1/toggle-lock")
            self.assertEqual(response.status_code, 302)
            self.assertIn("/", response.headers["Location"])

        # Saved lock untouched; the attempted lock (take 1) was rolled back.
        report = self.analysis()
        self.assertEqual(report["shots"][1]["locked_take_ids"], [3])
        self.assertEqual(report["shots"][0]["locked_take_ids"], [])
        after = json.dumps(report, sort_keys=True, ensure_ascii=False)
        self.assertEqual(before, after)

        # Following the flash after leaving the fault shows the retry prompt.
        page = self.client.get("/").data.decode()
        self.assertIn("重试", page)
        self.assertIn("保留", page)

        # Retrying the same lock once the solver is healthy succeeds.
        retry = self.post("/takes/1/toggle-lock", follow_redirects=True)
        self.assertEqual(retry.status_code, 200)
        report = self.analysis()
        self.assertEqual(report["shots"][0]["locked_take_ids"], [1])
        self.assertEqual(report["shots"][1]["locked_take_ids"], [3])

    def test_persistent_fault_renders_retry_page_when_following(self):
        self.post("/takes/3/toggle-lock")
        # Fault stays active through the redirect's GET /: homepage degrades
        # to a retry page instead of surfacing a 500.
        with mock.patch("app.analyze", side_effect=RuntimeError("boom")):
            response = self.post("/takes/1/toggle-lock", follow_redirects=True)
            self.assertEqual(response.status_code, 200)
            html = response.data.decode()
            self.assertIn("重试", html)
        # Once the patch is gone, saved state renders normally.
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.analysis()["shots"][1]["locked_take_ids"], [3])

    def test_patching_continuity_analyze_is_also_intercepted(self):
        # The app delegates late to continuity.analyze, so patching the
        # continuity module attribute is observed by the trial route too.
        with mock.patch.object(
            continuity, "analyze", side_effect=RuntimeError("boom")
        ):
            response = self.post("/takes/1/toggle-lock")
            self.assertEqual(response.status_code, 302)
        self.assertEqual(self.analysis()["shots"][0]["locked_take_ids"], [])
        page = self.client.get("/").data.decode()
        self.assertIn("重试", page)

    def test_unsolvable_trial_still_uses_rejection_message(self):
        # Existing semantics must survive the new error branch: unsolvable is
        # a normal rejection, distinct from a computation error.
        self.post("/takes/1/toggle-lock")  # lock valid take 1 (ends 半)
        response = self.post("/takes/6/toggle-lock", follow_redirects=True)
        html = response.data.decode()
        self.assertIn("无法锁定", html)
        self.assertIn("原锁定与候选保持不变", html)
        report = self.analysis()
        self.assertEqual(report["shots"][0]["locked_take_ids"], [1])
        self.assertEqual(report["shots"][2]["locked_take_ids"], [])


if __name__ == "__main__":
    unittest.main()
