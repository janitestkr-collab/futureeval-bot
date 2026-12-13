"""Static security & public-hygiene tests (H1 workflow pinning/gates, H5 data separation, H6 scrub)."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestWorkflowAndPublicHygiene(unittest.TestCase):
    def test_h1_github_actions_workflow_gates_and_sha_pinning(self) -> None:
        wf_path = REPO_ROOT / ".github" / "workflows" / "forecast.yml"
        self.assertTrue(wf_path.exists())
        text = wf_path.read_text(encoding="utf-8")

        # Explicit separate approval vars for live and smoke
        self.assertIn("ENABLE_LIVE_BOT", text)
        self.assertIn("ENABLE_SMOKE_BOT", text)
        self.assertIn("tournament_id", text)
        # Never silently default to minibench
        self.assertNotIn("|| 'minibench'", text)
        self.assertNotIn('|| "minibench"', text)

        # Every `uses:` MUST be pinned to a real 40-char hexadecimal commit SHA
        uses_lines = re.findall(r"^\s*uses:\s*([^\s#]+)", text, flags=re.MULTILINE)
        self.assertGreaterEqual(len(uses_lines), 6)
        sha_re = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
        for ref in uses_lines:
            self.assertRegex(ref, sha_re, f"Action reference is not pinned to a 40-char SHA: {ref!r}")

        # dry_run job MUST pass zero secrets
        dry_match = re.search(r"^\s{2}dry_run:\n(.*?)(?=^\s{2}[a-z_]+:|\Z)", text, flags=re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(dry_match)
        assert dry_match is not None
        self.assertNotIn("secrets.", dry_match.group(1))

        # H1: BOTH smoke_test AND live_forecast MUST require refs/heads/main (expression + exact case-sensitive shell gate)
        smoke_match = re.search(r"^\s{2}smoke_test:\n(.*?)(?=^\s{2}[a-z_]+:|\Z)", text, flags=re.MULTILINE | re.DOTALL)
        live_match = re.search(r"^\s{2}live_forecast:\n(.*?)(?=^\s{2}[a-z_]+:|\Z)", text, flags=re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(smoke_match)
        self.assertIsNotNone(live_match)
        assert smoke_match is not None and live_match is not None
        for job_name, job_body in (("smoke_test", smoke_match.group(1)), ("live_forecast", live_match.group(1))):
            self.assertIn("github.ref == 'refs/heads/main'", job_body)
            ref_gate_str = '[ "$GITHUB_REF" = "refs/heads/main" ]'
            self.assertIn(ref_gate_str, job_body, f"{job_name} missing exact case-sensitive GITHUB_REF gate")

            # Exact GITHUB_REF gate MUST appear BEFORE checkout, cache restore, and ANY secret exposure
            gate_idx = job_body.index(ref_gate_str)
            checkout_idx = job_body.index("actions/checkout@")
            cache_restore_idx = job_body.index("actions/cache/restore@")
            first_secret_idx = job_body.index("secrets.")
            self.assertLess(gate_idx, checkout_idx, f"{job_name}: GITHUB_REF gate must precede checkout")
            self.assertLess(gate_idx, cache_restore_idx, f"{job_name}: GITHUB_REF gate must precede cache restore")
            self.assertLess(gate_idx, first_secret_idx, f"{job_name}: GITHUB_REF gate must precede secrets")

            # Bot secrets MUST be scoped strictly to the single bot execution step
            steps_chunks = re.split(r"(?=^\s{6}-\s+name:)", job_body, flags=re.MULTILINE)
            secret_steps = [chunk for chunk in steps_chunks if "secrets." in chunk]
            self.assertEqual(
                len(secret_steps),
                1,
                f"{job_name}: expected secrets in exactly 1 bot execution step, found {len(secret_steps)}",
            )
            self.assertIn("scripts/run_bot.py", secret_steps[0])

            # Cache save MUST NOT execute if ref_gate failed
            self.assertIn("steps.ref_gate.outcome == 'success'", job_body)

        # H1: live_forecast MUST pin target to vars.TARGET_TOURNAMENT and exclude 32977 / bot-testing-area
        self.assertIn("inputs.tournament_id == vars.TARGET_TOURNAMENT", live_match.group(1))
        self.assertIn("vars.TARGET_TOURNAMENT != '32977'", live_match.group(1))
        self.assertIn("vars.TARGET_TOURNAMENT != 'bot-testing-area'", live_match.group(1))

        # C1: Actions cache keys MUST include github.run_attempt
        self.assertIn("${{ github.run_attempt }}", smoke_match.group(1))
        self.assertIn("${{ github.run_attempt }}", live_match.group(1))

    def test_h5_h6_zero_cached_data_json_and_zero_internal_traces_in_public_repo(self) -> None:
        # H5: Zero data/*.json files inside the MIT repository
        data_dir = REPO_ROOT / "data"
        self.assertTrue((data_dir / "README.md").exists())
        self.assertEqual(list(data_dir.glob("*.json")), [])

        # .gitignore excludes data/*.json
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("data/*.json", gitignore)

        # H6: Dynamic forbidden token patterns (constructed dynamically so this test stays clean)
        forbidden_patterns = [
            re.compile("JA" + "NI", re.IGNORECASE),
            re.compile("PL" + "EUM", re.IGNORECASE),
            re.compile("Stage" + r"\s*2", re.IGNORECASE),
            re.compile("Arch" + r"\s+[ABC]\b"),
            re.compile(r"(?<![A-Za-z])" + "[CDF]" + r":\\"),
            re.compile("\u20a9"),  # local currency symbol
            re.compile("K" + "RW"),  # local currency code
            re.compile("[\uac00-\ud7a3]"),  # Hangul syllables
        ]

        checked_files = 0
        for p in REPO_ROOT.rglob("*"):
            if not p.is_file():
                continue
            if ".git" in p.parts or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            content = p.read_text(encoding="utf-8", errors="strict")
            checked_files += 1
            for pat in forbidden_patterns:
                m = pat.search(content)
                self.assertIsNone(
                    m,
                    f"Hygiene violation in {p.relative_to(REPO_ROOT)}: matched {pat.pattern!r} -> {m.group(0) if m else ''!r}",
                )
        self.assertGreaterEqual(checked_files, 20)


if __name__ == "__main__":
    unittest.main()
