"""Offline checks for the predefined pandas-assisted generation experiment."""

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from aggregate_answers import load_recalls
from scripts.run_aggregate_llm import (
    AGGREGATE_IDS,
    DATA_PATH,
    compute_evidence,
    run_experiment,
)
from src.llm import GenerationSettings, LLMError, LLMResult, TokenUsage


class FakeLLM:
    settings = GenerationSettings()

    def __init__(self, fail=False):
        self.prompts = []
        self.fail = fail

    def generate(self, messages):
        self.prompts.append(messages[0]["content"])
        return LLMResult(
            text=None if self.fail else "Mock answer citing 23V001000.",
            model=self.settings.model,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            latency_seconds=0.1,
            error=LLMError("connection", "APIConnectionError", "Unavailable") if self.fail else None,
        )


class AggregateLLMTests(unittest.TestCase):
    @unittest.skipUnless(DATA_PATH.is_file(), "Local recall snapshot is not available")
    def test_snapshot_counts_match_notebook(self):
        # This is intentionally a regression check against the notebook's local
        # snapshot. A newer NHTSA download can legitimately change these counts.
        evidence = compute_evidence(load_recalls(DATA_PATH))
        self.assertEqual(
            {qid: evidence[qid]["campaign_count"] for qid in AGGREGATE_IDS[:-1]},
            {"q25": 8, "q30": 4, "q31": 6, "q32": 19},
        )
        for qid in AGGREGATE_IDS[:-1]:
            self.assertEqual(
                evidence[qid]["campaign_count"], len(set(evidence[qid]["source_records"]))
            )
        self.assertEqual(evidence["q33"]["counts_by_model"], {"CR-V": 8, "CIVIC": 4, "ACCORD": 6})

    def test_runner_keeps_gold_out_of_prompts_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            questions = root / "questions.csv"
            output = root / "results.json"
            data = root / "snapshot.txt"
            data.write_text("fixture snapshot")
            with questions.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "id", "question", "task_type", "gold_answer", "source_records"
                ])
                writer.writeheader()
                for qid in AGGREGATE_IDS:
                    writer.writerow({
                        "id": qid, "question": f"Question {qid}?", "task_type": "aggregate",
                        "gold_answer": "REFERENCE_ONLY_SENTINEL", "source_records": "99V999000",
                    })
            evidence = {
                qid: {"campaign_count": 1, "source_records": ["23V001000"]}
                for qid in AGGREGATE_IDS
            }
            llm = FakeLLM()
            with (
                patch("scripts.run_aggregate_llm.load_recalls", return_value=[{}]),
                patch("scripts.run_aggregate_llm.compute_evidence", return_value=evidence),
                redirect_stdout(io.StringIO()),
            ):
                payload = run_experiment(questions, data, output, llm, delay_seconds=0)
                with self.assertRaises(FileExistsError):
                    run_experiment(questions, data, output, llm, delay_seconds=0)
                failure_output = root / "failure.json"
                with self.assertRaisesRegex(RuntimeError, "connection"):
                    run_experiment(questions, data, failure_output, FakeLLM(fail=True), delay_seconds=0)
                self.assertFalse(failure_output.exists())

            self.assertEqual(len(llm.prompts), 5)
            self.assertEqual(json.loads(output.read_text()), payload)
            for result, prompt in zip(payload["results"], llm.prompts):
                self.assertNotIn("REFERENCE_ONLY_SENTINEL", prompt)
                self.assertNotIn("99V999000", prompt)
                self.assertIn("23V001000", prompt)
                self.assertEqual(result["prompt"], prompt)
                self.assertEqual(result["evidence"], evidence[result["id"]])
                self.assertEqual(result["retrieved_ids"], ["23V001000"])
                self.assertEqual(result["metadata"]["source_records"], ["99V999000"])
                self.assertEqual(result["metadata"]["gold_answer"], "REFERENCE_ONLY_SENTINEL")
                self.assertEqual(result["status"], "success")
                self.assertEqual(result["usage"]["total_tokens"], 15)


if __name__ == "__main__":
    unittest.main()
