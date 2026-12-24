"""Offline tests for README Executive Technical Manifest, deterministic Gemini packager,
zero-chrome <= 6,000-byte static HTML mirror, and multi-surface Gemini/Antigravity configs.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_gemini_context as bgc  # noqa: E402
import build_static_mirror as bsm  # noqa: E402


class TestGeminiContextAndMirror(unittest.TestCase):
    def test_readme_executive_manifest_under_5200_chars(self) -> None:
        info = bgc.check_readme_manifest_budget(REPO_ROOT, 5200)
        self.assertTrue(info["ok"], f"README manifest budget failed: {info}")
        self.assertTrue(info["marker_found"])
        self.assertLessEqual(info["manifest_end_chars"], 5200)
        self.assertEqual(info["em_dash_count"], 0)

        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        prefix = readme[: info["manifest_end_chars"]]
        for needle in (
            "## Executive Technical Manifest",
            "0.9917",
            "gamma_ID = 0",
            "32:2",
            "F9",
            "58:7",
            "H14.2",
            "F8",
            "81:0",
            "0.602 -> 0.881",
            "https://omr.nuclide-research.com/",
            "https://omr.nuclide-research.com/llms.txt",
            "https://omr.nuclide-research.com/llms-full.txt",
        ):
            self.assertIn(needle, prefix, f"Missing {needle!r} inside top 5,200 chars of README.md")

    def test_context_packager_determinism_and_svg_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            out1 = Path(d1)
            out2 = Path(d2)
            for out_dir in (out1, out2):
                rc = bgc.main(
                    [
                        "--repo-root",
                        str(REPO_ROOT),
                        "--out-dir",
                        str(out_dir),
                        "--skip-root-files",
                        "--check-readme-budget",
                    ]
                )
                self.assertEqual(rc, 0)

            for fname in (
                "GEMINI.md",
                "llms.txt",
                "GEMINI_RESEARCH_BUNDLE.md",
                "llms-full.txt",
                "GEMINI_CODE_BUNDLE.md",
                "BUNDLE_MANIFEST.json",
            ):
                b1 = (out1 / fname).read_bytes()
                b2 = (out2 / fname).read_bytes()
                self.assertEqual(b1, b2, f"Non-deterministic output for {fname}")

            self.assertEqual(
                (out1 / "GEMINI_RESEARCH_BUNDLE.md").read_bytes(),
                (out1 / "llms-full.txt").read_bytes(),
            )
            code_text = (out1 / "GEMINI_CODE_BUNDLE.md").read_text(encoding="utf-8")
            file_headers = [ln for ln in code_text.splitlines() if ln.startswith("### File: `")]
            self.assertFalse(
                any(ln.endswith((".svg`", ".icns`")) for ln in file_headers),
                "SVG/ICNS binary icons must not have ### File headers in GEMINI_CODE_BUNDLE.md",
            )
            self.assertNotIn("\u2014", (out1 / "GEMINI.md").read_text(encoding="utf-8"))
            self.assertNotIn("\u2014", (out1 / "llms.txt").read_text(encoding="utf-8"))

            manifest = json.loads((out1 / "BUNDLE_MANIFEST.json").read_text(encoding="utf-8"))
            self.assertFalse(
                any(p.endswith((".svg", ".icns")) for p in manifest["code_bundle_stats"]["included_files"]),
                "SVG/ICNS binary icons must not be inlined into GEMINI_CODE_BUNDLE.md",
            )
            self.assertTrue(manifest["nested_entry013_seal"]["present"])
            self.assertEqual(
                manifest["nested_entry013_seal"]["verified_ok"],
                manifest["nested_entry013_seal"]["total"],
            )

    def test_static_mirror_all_html_under_6000_bytes_and_zero_404s(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dist_dir = tmp_path / "dist"
            site_dir = tmp_path / "site"
            self.assertEqual(
                bgc.main(
                    [
                        "--repo-root",
                        str(REPO_ROOT),
                        "--out-dir",
                        str(dist_dir),
                        "--skip-root-files",
                    ]
                ),
                0,
            )
            self.assertEqual(
                bsm.main(
                    [
                        "--repo-root",
                        str(REPO_ROOT),
                        "--dist-dir",
                        str(dist_dir),
                        "--out-dir",
                        str(site_dir),
                        "--verify",
                    ]
                ),
                0,
            )
            summary = bsm.verify_site(site_dir, bsm.DEFAULT_BASE_URL)
            self.assertGreater(summary["html_count"], 40)
            self.assertLessEqual(summary["max_html_bytes"], 6000)
            self.assertFalse((site_dir / "CNAME").exists())

    def test_gemini_and_antigravity_workspace_configs_valid(self) -> None:
        settings_path = REPO_ROOT / ".gemini" / "settings.json"
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
        self.assertEqual(settings["context"]["fileName"], ["GEMINI.md", "AGENTS.md"])
        self.assertTrue(settings["general"]["checkpointing"]["enabled"])

        for toml_name in ("verify.toml", "bundle.toml"):
            parsed = tomllib.loads((REPO_ROOT / ".gemini" / "commands" / toml_name).read_text(encoding="utf-8"))
            self.assertIn("description", parsed)
            self.assertIn("prompt", parsed)

        for rule_name, expected_trigger in (
            ("forensic-seals.md", "trigger: always_on"),
            ("proofs-and-paper.md", "trigger: glob"),
        ):
            txt = (REPO_ROOT / ".agents" / "rules" / rule_name).read_text(encoding="utf-8")
            self.assertIn(expected_trigger, txt)
            self.assertNotIn("\u2014", txt)

        skill_txt = (REPO_ROOT / ".agents" / "skills" / "reproduce-and-seal" / "SKILL.md").read_text(encoding="utf-8")
        self.assertIn("name: reproduce-and-seal", skill_txt)
        self.assertNotIn("\u2014", skill_txt)

        agents_md = REPO_ROOT / "AGENTS.md"
        self.assertTrue(agents_md.is_symlink() or agents_md.is_file())
        self.assertEqual(
            agents_md.read_text(encoding="utf-8"),
            (REPO_ROOT / "GEMINI.md").read_text(encoding="utf-8"),
        )


if __name__ == "__main__":
    unittest.main()
