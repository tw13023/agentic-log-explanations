"""Offline tests for Section 41 collection and analysis."""
from contextlib import closing
from pathlib import Path
import tempfile
import unittest

import analyze_grader_extension as analysis
import grader_extension as ext


def reply(model, decision="YES"):
    return {"model": model, "choices": [{"finish_reason": "stop", "message": {"content": decision}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1}}


def manifest(reserve=0.05):
    view = {"stage": 1, "claim_id": "a", "evidence": "E0-L1 example", "claim": "example claim"}
    return {"jobs": [{"id": model, "payload": ext.make_payload(view, model), "reserve": reserve}
                     for model in ext.MODELS],
            "caps": {"new_usd": 20, "study_usd": 40, "active_seconds": 9000},
            "max_attempts_per_job": 2, "pricing_ceiling_per_million": ext.pilot.RATE}


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(temp) / "study.sqlite"
        self.db = self.enterContext(closing(ext.ledger(self.path, "example")))

    def run_fake(self, config=None, send=None, **kwargs):
        return ext.run_jobs(self.db, config or manifest(), send or (lambda p: (200, reply(p["model"]))),
                            kwargs.pop("prior", 13.66), emit=lambda _: None, **kwargs)

    def test_identical_messages_and_no_labels(self):
        data = {"claim": "x", "evidence": "y", "human": "this must stay local"}
        a, b = [ext.make_payload(data, model) for model in ext.MODELS]
        self.assertEqual(a["messages"], b["messages"])
        self.assertNotIn(data["human"], str(a))
        self.assertNotIn("temperature", a)
        self.assertEqual(b["temperature"], 0)

    def test_resume_and_durable_reservation(self):
        def check(payload):
            row = self.db.execute("SELECT status,reserve FROM attempts ORDER BY id DESC LIMIT 1").fetchone()
            self.assertEqual(tuple(row), ("inflight", 0.05))
            return 200, reply(payload["model"])

        self.assertEqual(self.run_fake(send=check, limit=1), "requested checkpoint")
        self.assertEqual(self.run_fake(send=check), "complete")
        self.assertEqual(tuple(ext.totals(self.db))[:2], (2, 2))

    def test_unknown_request_never_retried(self):
        def uncertain(_):
            raise ext.RequestDeadline()

        self.assertEqual(self.run_fake(send=uncertain), "unknown")
        self.assertEqual(self.run_fake(), "prior dispatch needs reconciliation")
        self.assertEqual(tuple(ext.totals(self.db)), (0, 1, 0.05))

    def test_crash_recovery(self):
        with self.db:
            self.db.execute("INSERT INTO sessions(id,started,elapsed) VALUES(1,0,3)")
            self.db.execute("INSERT INTO attempts(job,session,status,reserve,started) "
                            "VALUES ('test',1,'inflight',0.05,0)")
        self.assertEqual(self.run_fake(), "prior dispatch needs reconciliation")
        self.assertEqual(self.db.execute("SELECT elapsed FROM sessions").fetchone()[0], 68)
        self.assertEqual(self.db.execute("SELECT status FROM attempts").fetchone()[0], "unknown")

    def test_safe_connect_retry_is_bounded(self):
        def offline(_):
            raise ConnectionError()

        self.assertEqual(self.run_fake(send=offline), "not_sent")
        self.assertEqual(self.run_fake(send=offline), "not_sent")
        self.assertEqual(self.run_fake(send=offline), "safe connection retry exhausted")
        self.assertEqual(tuple(ext.totals(self.db)), (0, 2, 0))

    def test_extension_cap(self):
        self.assertEqual(self.run_fake(manifest(20.01)), "spend cap")
        self.assertEqual(tuple(ext.totals(self.db)), (0, 0, 0))

    def test_overall_cap(self):
        self.assertEqual(self.run_fake(prior=39.96), "spend cap")
        self.assertEqual(tuple(ext.totals(self.db)), (0, 0, 0))

    def test_active_time_cap(self):
        config = manifest()
        config["caps"]["active_seconds"] = ext.REQUEST_SECONDS
        self.assertEqual(self.run_fake(config), "active time cap")
        self.assertEqual(tuple(ext.totals(self.db)), (0, 0, 0))

    def test_format_error(self):
        self.assertEqual(self.run_fake(send=lambda p: (200, reply(p["model"], "YES."))), "invalid")
        self.assertEqual(self.run_fake(), "prior dispatch needs reconciliation")

    def test_quota_stop(self):
        self.assertEqual(self.run_fake(send=lambda p: (429, {"error": {"code": "insufficient_quota"}})), "quota")
        self.assertEqual(self.run_fake(), "prior dispatch needs reconciliation")

    def test_reject_model_change(self):
        self.assertEqual(self.run_fake(send=lambda p: (200, reply("different"))), "model_mismatch")

    def test_single_class_and_pairwise_missingness(self):
        views = [{"claim_id": str(i), "dataset": "BGL", "condition": "c1", "type": "contrast"} for i in range(3)]
        human = {"0": "unsupported", "1": "unsupported", "2": "unable_to_assess"}
        candidate, baseline = {"0": "NO", "2": "YES"}, {"0": "YES", "1": "YES", "2": "YES"}
        result = analysis.comparison(views, human, candidate, baseline)["BGL/c1/contrast"]
        self.assertEqual(result["candidate_minus_baseline_FAR"], -1)
        self.assertIsNone(result["candidate_minus_baseline_FRR"])
        self.assertEqual(result["excluded_from_pair"], 2)
        for cell in analysis.with_baselines(ext.ah.cells(views, human, candidate, ext.ah.by_type)).values():
            self.assertIsNone(cell["balanced_accuracy"])
            self.assertEqual(cell["constant_no_agreement"], 1)


if __name__ == "__main__":
    unittest.main()
