"""Local-only writer ownership, durability and workflow isolation."""
import io
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from futureeval.bot_runner import ForecastLedger, main
import test_bot_runner_e2e as fixtures


class PrivateLedgerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "private.sqlite3"

    def test_run_lock_excludes_other_writers_before_any_transport(self):
        eco = fixtures._MockEcosystem(credits_sequence=[50.0])
        runner = fixtures.TestBotRunnerE2E()._build_runner(eco, self.path, stream=io.StringIO())
        with runner.ledger.writer():
            with patch.object(runner.committee.client, "begin_run_budget") as begin:
                self.assertEqual(runner.run()["errors"], 1)
                self.assertFalse(runner.last_run_complete)
                begin.assert_not_called()
            with self.assertRaises(FileExistsError):
                ForecastLedger(self.path, hmac_key="unit-test-hmac-secret")
        self.assertFalse(self.path.with_suffix(".sqlite3.lock").exists())

    def test_lost_lock_or_invalid_status_stops_before_transport_with_one_summary(self):
        eco = fixtures._MockEcosystem(credits_sequence=[50.0])
        stream = io.StringIO()
        runner = fixtures.TestBotRunnerE2E()._build_runner(eco, self.path, stream=stream)
        lock = self.path.with_suffix(".sqlite3.lock")
        def lose_lock():
            lock.unlink()
        with patch.object(runner.committee.client, "begin_run_budget", side_effect=lose_lock):
            self.assertGreater(runner.run()["errors"], 0)
        self.assertFalse(eco.submitted_forecasts)
        self.assertEqual(len(stream.getvalue().splitlines()), 1)
        runner.ledger.record_forecast_posted(question_id=1, post_id=2, mode="live-tournament",
                                             tournament="demo", forecast_http_status=201)
        with runner.ledger._sqlite_conn() as conn:
            conn.execute("UPDATE forecasted_questions_v2 SET status='unknown'")
            conn.commit()
        with patch.object(runner.committee.client, "begin_run_budget") as begin:
            runner.run()
            begin.assert_not_called()


    def test_stale_lock_blocks_init_and_is_never_stolen(self):
        lock = self.path.with_suffix(".sqlite3.lock")
        lock.write_bytes(b"stale")
        with self.assertRaises(FileExistsError):
            ForecastLedger(self.path, hmac_key="local")
        self.assertFalse(self.path.exists())
        self.assertEqual(lock.read_bytes(), b"stale")

    def test_durable_restart_key_binding_and_missing_file(self):
        book = ForecastLedger(self.path, hmac_key="local")
        with book._sqlite_conn() as conn:
            self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(conn.execute("PRAGMA synchronous").fetchone()[0], 2)
        book.record_forecast_posted(question_id=90391821, post_id=88919292,
                                    mode="live-tournament", tournament="demo", forecast_http_status=201)
        with self.assertRaises(RuntimeError):
            ForecastLedger(self.path, hmac_key="changed")
        same = ForecastLedger(self.path, hmac_key="local", require_existing=True)
        self.assertEqual(same.get_status(90391821), "forecast_posted")
        self.assertNotIn(b"90391821", self.path.read_bytes())
        self.path.unlink()
        with self.assertRaises(sqlite3.Error):
            same.count()
        with self.assertRaises(FileNotFoundError):
            ForecastLedger(self.path, hmac_key="local", require_existing=True)

    def test_corrupt_or_empty_file_is_never_reinitialized(self):
        self.path.touch()
        with self.assertRaises(RuntimeError):
            ForecastLedger(self.path, hmac_key="local")
        self.assertEqual(self.path.stat().st_size, 0)

    def test_crash_leaves_lock_and_fails_closed(self):
        book = ForecastLedger(self.path, hmac_key="local")
        with self.assertRaises(KeyboardInterrupt):
            with book.writer():
                raise KeyboardInterrupt()
        self.assertTrue(self.path.with_suffix(".sqlite3.lock").exists())

    def test_cli_rejects_ephemeral_or_checkout_storage_before_network(self):
        with patch.dict(os.environ, {"LEDGER_HMAC_KEY": "local"}), patch("sys.stdout", io.StringIO()), \
                patch("futureeval.bot_runner.urllib_transport") as http:
            for path in [":memory:", "state/live.json", str(ROOT / "state" / "forbidden.sqlite3")]:
                self.assertNotEqual(main(["--mode", "bot-testing-area", "--tournament", "32977",
                                          "--ledger-path", path]), 0)
            http.assert_not_called()

    def test_cli_bootstrap_only_once_without_network(self):
        # Simulate a separate checkout while keeping test state in the temporary directory.
        code = str(self.path.parent / "app/src/futureeval/bot_runner.py")
        with patch("futureeval.bot_runner.__file__", code), patch.dict(os.environ, {"LEDGER_HMAC_KEY": "local"}), \
                patch("sys.stdout", io.StringIO()), patch("socket.getaddrinfo") as dns:
            args = ["--init-ledger", "--ledger-path", str(self.path)]
            self.assertEqual(main(args), 0)
            self.assertNotEqual(main(args), 0)
            dns.assert_not_called()

    def test_failed_post_receipt_commit_stops_all_writes_and_reservation_blocks_retry(self):
        eco = fixtures._MockEcosystem(credits_sequence=[50.0])
        build = fixtures.TestBotRunnerE2E()._build_runner
        runner = build(eco, self.path, stream=io.StringIO())
        with patch.object(runner.ledger, "record_forecast_posted", side_effect=sqlite3.OperationalError()):
            self.assertEqual(runner.run()["errors"], 1)
        self.assertEqual(runner.ledger.get_status(90101), "reserved")
        self.assertEqual(len(eco.submitted_forecasts), 1)
        self.assertFalse(eco.submitted_comments)
        retry = build(eco, self.path, stream=io.StringIO())
        retry.run()
        self.assertEqual(sum(batch[0]["question"] == 90101 for batch in eco.submitted_forecasts), 1)


    def test_actions_never_cache_or_upload_ledger(self):
        workflow = (ROOT / ".github/workflows/forecast.yml").read_text(encoding="utf-8")
        for forbidden in ("actions/cache", "upload-artifact", "download-artifact", "pull_request"):
            self.assertNotIn(forbidden, workflow)
        self.assertEqual(workflow.count("github.event.repository.private == true"), 2)
        self.assertEqual(workflow.count("self-hosted"), 2)
        self.assertEqual(workflow.count(' [ "$GITHUB_REF" = "refs/heads/main" ]'), 2)
