"""Answer the five aggregate questions using pandas evidence and the shared LLM.

Run from the repository root:
    python -m scripts.run_aggregate_llm
    python scripts/grade.py results/aggregate_llm_results.json

This is predefined aggregation supplied to the LLM, not model-generated queries.
Reference answers and reference IDs are saved only in grading metadata.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from aggregate_answers import ROOT, count_campaigns, load_recalls
from src.llm import GROQ_API_KEY_ENV, GroqLLM


EXPERIMENT_LABEL = "predefined aggregation supplied to the LLM"
DATA_PATH = ROOT / "data/raw/FLAT_RCL_POST_2010.txt"
OUTPUT_PATH = ROOT / "results/aggregate_llm_results.json"

# Deliberately predefined question-to-function mapping for this five-question
# experiment. These parameters come from the questions, never their gold labels.
# q25/q30/q31 count model-year campaigns; q32 counts Honda report-year campaigns;
# q33 compares the three model-year counts. The notebook's top_components example
# is an additional question, not one of these five, so it is not run here.
MODEL_QUESTIONS = {"q25": "CR-V", "q30": "CIVIC", "q31": "ACCORD"}
AGGREGATE_IDS = (*MODEL_QUESTIONS, "q32", "q33")

PROMPT_TEMPLATE = """Answer the question using ONLY the computed pandas results below.
The counts are distinct recall campaigns (CAMPNO), restricted to vehicle recalls
(RCLTYPECD = V). The source_records lists contain the complete supporting campaign
IDs for each calculation, not a top-k sample. Model year and report year are
different filters; use the filters shown in the results.
State the requested count or comparison and cite the supporting campaign IDs.
Do not invent facts or IDs. If these results do not answer the question, say
"I don't know."

Computed results:
{evidence}

Question: {question}"""


def default_questions_path() -> Path:
    requested = ROOT / "data/questions.csv"
    return requested if requested.is_file() else ROOT / "data/processed/questions.csv"


def load_aggregate_questions(path: Path) -> list[dict]:
    """Read the CSV's exact five aggregate questions and preserve grading labels."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "question", "task_type", "gold_answer", "source_records"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Question CSV must contain columns: {sorted(required)}")
        rows = [row for row in reader if row["task_type"] == "aggregate"]

    ids = [row["id"] for row in rows]
    if len(ids) != len(AGGREGATE_IDS) or set(ids) != set(AGGREGATE_IDS):
        raise ValueError(
            f"Aggregate question IDs differ: expected {list(AGGREGATE_IDS)}, found {ids}"
        )
    by_id = {}
    for row in rows:
        if not row["question"].strip() or not row["gold_answer"].strip():
            raise ValueError(f"Missing question or grading reference for {row['id']}")
        by_id[row["id"]] = {
            "id": row["id"],
            "question": row["question"],
            "metadata": {
                "task_type": row["task_type"],
                "gold_answer": row["gold_answer"],
                "source_records": [
                    value.strip() for value in row["source_records"].split(";")
                    if value.strip()
                ],
            },
        }
    return [by_id[question_id] for question_id in AGGREGATE_IDS]


def compute_evidence(df) -> dict[str, dict]:
    """Reuse the pandas functions; no question metadata enters this calculation."""
    evidence = {
        question_id: count_campaigns(
            df, make="HONDA", model=model, model_year=2019, recall_type="V"
        )
        for question_id, model in MODEL_QUESTIONS.items()
    }
    evidence["q32"] = count_campaigns(
        df, make="HONDA", report_year=2023, recall_type="V"
    )
    vehicle_results = {
        model: evidence[question_id] for question_id, model in MODEL_QUESTIONS.items()
    }
    evidence["q33"] = {
        "counts_by_model": {
            model: result["campaign_count"] for model, result in vehicle_results.items()
        },
        "vehicle_results": vehicle_results,
        "source_records": sorted({
            campaign_id for result in vehicle_results.values()
            for campaign_id in result["source_records"]
        }),
    }
    return evidence


def build_prompt(question: str, evidence: dict) -> str:
    """Accept only question text and data-derived evidence, never grading metadata."""
    return PROMPT_TEMPLATE.format(
        question=question, evidence=json.dumps(evidence, indent=2, ensure_ascii=False)
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_experiment(
    questions_path: Path,
    data_path: Path,
    output_path: Path,
    llm: GroqLLM | None = None,
    *,
    delay_seconds: float = 2.0,
) -> dict:
    """Write a complete run in RAG format; refuse to replace any existing output.

    On an inference failure, stop without writing a partial experiment or trying
    another provider/model. The same output path can then be used for a retry.
    """
    if output_path.exists():
        raise FileExistsError(f"Output already exists; choose another --output: {output_path}")
    questions = load_aggregate_questions(questions_path)
    started_at = datetime.now(timezone.utc).isoformat()
    preparation_started = time.perf_counter()
    df = load_recalls(data_path)
    evidence_by_id = compute_evidence(df)
    aggregation_seconds = time.perf_counter() - preparation_started
    data_sha256 = sha256_file(data_path)
    inference = llm or GroqLLM()
    results = []

    for item in questions:
        evidence = evidence_by_id[item["id"]]
        prompt = build_prompt(item["question"], evidence)
        print(f"{item['id']}: generating from computed counts and campaign IDs")
        response = inference.generate([{"role": "user", "content": prompt}])
        if not response.ok:
            # Print only the category, never the key or a raw provider exception.
            raise RuntimeError(
                f"Groq generation failed for {item['id']} ({response.error.category}); "
                "no results file was written"
            )
        results.append({
            "id": item["id"],
            "question": item["question"],
            "metadata": item["metadata"],
            "retrieved_ids": evidence["source_records"],
            "retrieval_method": "predefined_pandas_aggregation",
            "status": "success",
            "answer": response.text,
            "model": response.model,
            "latency_seconds": response.latency_seconds,
            "usage": response.usage.to_dict(),
            "error": None,
            "finish_reason": response.finish_reason,
            "evidence": evidence,
            "prompt": prompt,
        })
        if delay_seconds > 0 and len(results) < len(questions):
            time.sleep(delay_seconds)

    output = {
        "run": {
            "system": "pandas_assisted_answer_generation",
            "experiment_label": EXPERIMENT_LABEL,
            "model": inference.settings.model,
            "generation_settings": inference.settings.to_dict(),
            "prompt_template": PROMPT_TEMPLATE,
            "questions_file": str(questions_path),
            "questions_sha256": sha256_file(questions_path),
            "question_ids": list(AGGREGATE_IDS),
            "question_count": len(results),
            "data_file": str(data_path),
            "data_sha256": data_sha256,
            "aggregation_script_sha256": sha256_file(ROOT / "aggregate_answers.py"),
            "runner_sha256": sha256_file(Path(__file__)),
            "loaded_rows": len(df),
            "count_unit": "distinct CAMPNO",
            "recall_type": "V",
            "aggregation_seconds": aggregation_seconds,
            "started_at": started_at,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also prevents overwriting a file created during the run.
    with output_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=default_questions_path())
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args(argv)

    try:
        from dotenv import load_dotenv
        from groq import Groq

        load_dotenv(ROOT / ".env")
        if not os.getenv(GROQ_API_KEY_ENV):
            raise ValueError("GROQ_API_KEY is not set; configure it in the environment or .env")
        # Reuse the shared inference wrapper/settings; bound network waits and
        # disable SDK retries so an unreachable API is reported without workarounds.
        inference = GroqLLM(client=Groq(timeout=60.0, max_retries=0))
        output = run_experiment(args.questions, args.data, args.output, llm=inference)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Aggregate LLM experiment failed: {exc}\n")

    print(f"Saved {len(output['results'])} results to {args.output}")
    print(f"Experiment: {EXPERIMENT_LABEL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
