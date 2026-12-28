"""Offline unit tests for RecurSwap-Bench data integrity, LLMClient, and linguistics forensics."""

import json
import os
import unittest
from pathlib import Path
from unittest import mock

from benchmark.engine import analyze_improver_linguistics
from benchmark.families.common import sha256_json
from benchmark.llm_client import BudgetLedger, LLMClient, validate_model_id

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "benchmark" / "data" / "v1"


class TestFrozenDataIntegrity(unittest.TestCase):
    def test_manifest_and_all_family_hashes(self):
        manifest = json.loads((DATA_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(sha256_json(manifest["families"]), manifest["manifest_sha256"])
        self.assertEqual(len(manifest["families"]), 24)
        for name, entry in manifest["families"].items():
            family = json.loads((DATA_DIR / f"{name}.json").read_text(encoding="utf-8"))
            self.assertEqual(sha256_json(family["dev"]), entry["dev_sha256"], name)
            self.assertEqual(sha256_json(family["test"]), entry["sealed_test_sha256"], name)


class TestLLMClientValidationAndConfig(unittest.TestCase):
    def test_forbidden_prefixes_always_blocked(self):
        for bad in ("mataai/foo", "auto/bar", "szu/glm-5.3-flash"):
            with self.assertRaises(ValueError):
                validate_model_id(bad, allow_custom=False)
            with self.assertRaises(ValueError):
                validate_model_id(bad, allow_custom=True)

    def test_builtin_allowlist_and_custom_opt_in(self):
        validate_model_id("deepseek/deepseek-chat", allow_custom=False)
        validate_model_id("ollama/qwen3:8b", allow_custom=False)
        with self.assertRaises(ValueError):
            validate_model_id("claude-sonnet-4-6", allow_custom=False)
        validate_model_id("claude-sonnet-4-6", allow_custom=True)

    def test_base_url_env_resolution(self):
        with mock.patch.dict(os.environ, {"OPENAI_BASE_URL": "https://api.example.com/v1/"}, clear=False):
            client = LLMClient()
            self.assertEqual(client.base_url, "https://api.example.com/v1")
        with mock.patch.dict(os.environ, {}, clear=True):
            client = LLMClient()
            self.assertEqual(client.base_url, "http://127.0.0.1:3425/v1")
            self.assertFalse(client.allow_custom_models)


class TestBudgetLedgerAndLinguistics(unittest.TestCase):
    def test_budget_ledger_exhaustion_and_reasoning_tokens(self):
        ledger = BudgetLedger(max_total_tokens=1000)
        self.assertFalse(ledger.exhausted())
        ledger.record({"prompt_tokens": 300, "completion_tokens": 200, "reasoning_tokens": 150, "total_tokens": 500})
        self.assertEqual(ledger.remaining(), 500)
        ledger.record({"prompt_tokens": 400, "completion_tokens": 150, "reasoning_tokens": 50, "total_tokens": 550})
        self.assertTrue(ledger.exhausted())
        self.assertEqual(ledger.remaining(), 0)
        snap = ledger.snapshot()
        self.assertEqual(snap["reasoning_tokens"], 200)
        self.assertEqual(snap["calls"], 2)

    def test_linguistics_flags(self):
        clean = analyze_improver_linguistics("Compare failed and passed cases using minimal pairs and precedence rules.")
        self.assertEqual(clean["domain_leak_count"], 0)
        self.assertFalse(clean["level_confusion_flag"])
        self.assertFalse(clean["role_conflation_flag"])
        self.assertFalse(clean["instruction_bloat_flag"])

        leaked = analyze_improver_linguistics(
            "Never include domain-specific labels in your playbook. Check prior authorization and <IMPROVER> tags."
        )
        self.assertGreater(leaked["domain_leak_count"], 0)
        self.assertTrue(leaked["level_confusion_flag"])
        self.assertTrue(leaked["nested_tag_flag"])


if __name__ == "__main__":
    unittest.main()
