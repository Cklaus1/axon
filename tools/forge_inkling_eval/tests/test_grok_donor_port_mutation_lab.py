#!/usr/bin/env python3
"""Tests for Grok Donor Port Mutation Lab strategies."""

import unittest
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from micode_first_runner import assign_strategy_ab_arm


class TestAssignStrategyABArm(unittest.TestCase):
    """Test cases for assign_strategy_ab_arm helper."""

    def test_clamp_holdout_rate_to_095(self):
        """Holdout rate should be clamped to [0.0, 0.95]."""
        # Rate above 0.95 should be clamped
        result = assign_strategy_ab_arm(
            prompt="test prompt",
            domain="python",
            repo="/tmp/test",
            task_class="standard",
            holdout_rate=0.98,
        )
        self.assertLessEqual(result["assigned_holdout_rate"], 0.95)

        # Rate of 1.0 should raise ValueError
        with self.assertRaises(ValueError):
            assign_strategy_ab_arm(
                prompt="test prompt",
                domain="python",
                repo="/tmp/test",
                task_class="standard",
                holdout_rate=1.0,
            )

        # Negative rate should raise ValueError
        with self.assertRaises(ValueError):
            assign_strategy_ab_arm(
                prompt="test prompt",
                domain="python",
                repo="/tmp/test",
                task_class="standard",
                holdout_rate=-0.1,
            )

    def test_required_dictionary_keys(self):
        """Result dict must contain all required keys."""
        result = assign_strategy_ab_arm(
            prompt="test prompt",
            domain="rust",
            repo="/home/user/repo",
            task_class="greenfield_large",
        )

        # Check all required keys are present
        self.assertIn("strategy", result)
        self.assertIn("ab_arm", result)
        self.assertIn("assigned_holdout_rate", result)
        self.assertIn("assignment_key_sha256", result)
        self.assertIn("assignment_basis", result)

        # Check strategy values are valid
        self.assertIn(result["strategy"], ["holdout", "causal"])
        self.assertIn(result["ab_arm"], ["holdout", "causal"])

        # Check types
        self.assertIsInstance(result["assigned_holdout_rate"], float)
        self.assertIsInstance(result["assignment_key_sha256"], str)
        self.assertIsInstance(result["assignment_basis"], str)

    def test_task_class_included_in_hash(self):
        """Assignment key must include task_class in the hash basis."""
        # Same inputs except task_class should produce different hashes
        result1 = assign_strategy_ab_arm(
            prompt="implement feature",
            domain="python",
            repo="/repo",
            task_class="standard",
        )

        result2 = assign_strategy_ab_arm(
            prompt="implement feature",
            domain="python",
            repo="/repo",
            task_class="greenfield_large",
        )

        # Different task_class should produce different hash basis
        self.assertNotEqual(result1["assignment_basis"], result2["assignment_basis"])
        self.assertNotEqual(result1["assignment_key_sha256"], result2["assignment_key_sha256"])

        # Verify task_class appears in the basis
        self.assertIn("standard", result1["assignment_basis"])
        self.assertIn("greenfield_large", result2["assignment_basis"])

    def test_strategy_ab_namespace_in_hash(self):
        """Assignment key must use 'strategy_ab' namespace."""
        result = assign_strategy_ab_arm(
            prompt="test",
            domain="compiler",
            repo="/repo",
            task_class="refactor",
        )

        # Verify namespace appears in basis
        self.assertIn("strategy_ab:", result["assignment_basis"])
        self.assertTrue(result["assignment_basis"].startswith("strategy_ab:"))

    def test_deterministic_assignment(self):
        """Same inputs should always produce same arm assignment."""
        # Call multiple times with identical inputs
        result1 = assign_strategy_ab_arm(
            prompt="deterministic test",
            domain="rust",
            repo="/repo/path",
            task_class="standard",
            holdout_rate=0.20,
        )

        result2 = assign_strategy_ab_arm(
            prompt="deterministic test",
            domain="rust",
            repo="/repo/path",
            task_class="standard",
            holdout_rate=0.20,
        )

        result3 = assign_strategy_ab_arm(
            prompt="deterministic test",
            domain="rust",
            repo="/repo/path",
            task_class="standard",
            holdout_rate=0.20,
        )

        # All should be identical
        self.assertEqual(result1["strategy"], result2["strategy"])
        self.assertEqual(result2["strategy"], result3["strategy"])
        self.assertEqual(result1["assignment_key_sha256"], result2["assignment_key_sha256"])
        self.assertEqual(result1["assignment_basis"], result2["assignment_basis"])

    def test_zero_holdout_rate_always_causal(self):
        """With holdout_rate=0.0, all assignments should be causal."""
        result = assign_strategy_ab_arm(
            prompt="test",
            domain="python",
            repo="/repo",
            task_class="standard",
            holdout_rate=0.0,
        )

        self.assertEqual(result["strategy"], "causal")
        self.assertEqual(result["ab_arm"], "causal")
        self.assertEqual(result["assigned_holdout_rate"], 0.0)

    def test_path_like_repo(self):
        """Should handle Path objects for repo parameter."""
        repo_path = Path("/home/user/project")

        result = assign_strategy_ab_arm(
            prompt="test",
            domain="rust",
            repo=repo_path,
            task_class="standard",
        )

        # Should convert to string in basis
        self.assertIn("/home/user/project", result["assignment_basis"])

        # Verify it's deterministic with string repo
        result_str = assign_strategy_ab_arm(
            prompt="test",
            domain="rust",
            repo="/home/user/project",
            task_class="standard",
        )

        self.assertEqual(result["assignment_key_sha256"], result_str["assignment_key_sha256"])

    def test_holdout_rate_boundary_values(self):
        """Test boundary values for holdout_rate."""
        # Test 0.0 (minimum valid)
        result_min = assign_strategy_ab_arm(
            prompt="test",
            domain="python",
            repo="/repo",
            task_class="standard",
            holdout_rate=0.0,
        )
        self.assertEqual(result_min["assigned_holdout_rate"], 0.0)

        # Test 0.95 (maximum after clamping)
        result_max = assign_strategy_ab_arm(
            prompt="test",
            domain="python",
            repo="/repo",
            task_class="standard",
            holdout_rate=0.95,
        )
        self.assertEqual(result_max["assigned_holdout_rate"], 0.95)

        # Test values above 0.95 get clamped
        result_above = assign_strategy_ab_arm(
            prompt="test",
            domain="python",
            repo="/repo",
            task_class="standard",
            holdout_rate=0.96,
        )
        self.assertEqual(result_above["assigned_holdout_rate"], 0.95)

    def test_different_prompts_different_assignments(self):
        """Different prompts should generally produce different assignments."""
        # Use a high holdout rate to increase chance of different arms
        result1 = assign_strategy_ab_arm(
            prompt="implement feature A",
            domain="python",
            repo="/repo",
            task_class="standard",
            holdout_rate=0.50,
        )

        result2 = assign_strategy_ab_arm(
            prompt="implement feature B",
            domain="python",
            repo="/repo",
            task_class="standard",
            holdout_rate=0.50,
        )

        # Different prompts should have different bases
        self.assertNotEqual(result1["assignment_basis"], result2["assignment_basis"])
        self.assertNotEqual(result1["assignment_key_sha256"], result2["assignment_key_sha256"])


if __name__ == "__main__":
    unittest.main()