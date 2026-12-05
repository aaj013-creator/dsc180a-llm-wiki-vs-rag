# Exploring the Capabilities and Limitations of RAG for Automotive Safety Recall Question Answering

DSC 180A Capstone, Quarter 1 Project

Mentor: Ryan Lingo (Honda Research Institute, 99P Labs)

Team: Aarushi Jain, Ryan Tang, Shawn Cheng, Henry Liu

## Overview

Large language models (LLMs) can answer many general questions, but answering questions about a specific domain requires access to external knowledge. This project studies question answering over vehicle safety recalls published by the National Highway Traffic Safety Administration (NHTSA). We compare:

- **LLM-only baseline:** the model answers from its own knowledge, with no access to the recall records
- **Dense RAG:** campaign documents are embedded, and the five most similar are retrieved for each question
- **BM25 RAG:** the same pipeline with keyword (lexical) retrieval
- **Chunking strategies:** nine ways of splitting and organizing recall records for dense retrieval
- **Pandas-assisted aggregation:** counts computed with pandas are supplied to the LLM for aggregate questions

All systems are evaluated on 39 questions across eight types (lookup with and without campaign IDs, synthesis, two-hop, comparison, filtered list, aggregate, and unanswerable).

## Evaluation Scorecard

| Metric | Description |
| --- | --- |
| Answer correctness | LLM judge score (1, 0.5, or 0) against a reference answer, spot-checked by hand |
| Retrieval recall | Fraction of reference recall campaigns among the retrieved documents |
| Abstention | Whether the system says it does not know, which is correct only for unanswerable questions |
| Cost | Tokens used per question |

The evaluation question set is in `data/processed/questions.csv`, with each question's type, reference answer, and supporting NHTSA campaign numbers. `scripts/convert_questions.py` converts it to `data/evaluation/questions.json`, the format the systems read.

## Repository Structure

```
.
├── data/
│   ├── raw/          # NHTSA post-2010 recall flat file (not committed)
│   └── processed/    # Cleaned records and evaluation question set
├── notebooks/        # Exploration and analysis
├── results/          # Scorecard outputs
├── src/              # Source code (data download, baselines, evaluation)
├── run.py            # Runs the pipeline
├── requirements.txt  # Python dependencies
└── README.md
```

## Getting the Data

The RAG experiments use NHTSA's bulk, post-2010 recalls dataset, not the
vehicle-specific JSON API. The required input is the tab-delimited file
`FLAT_RCL_POST_2010.txt`. The loader in `src/rag.py` expects that exact filename
at `data/raw/FLAT_RCL_POST_2010.txt`.

Download the official
[`FLAT_RCL_POST_2010.zip`](https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip)
archive and extract it into `data/raw/`. These commands work anywhere Python is
available:

```
python -c "from pathlib import Path; from urllib.request import urlretrieve; p = Path('data/raw'); p.mkdir(parents=True, exist_ok=True); urlretrieve('https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip', p / 'FLAT_RCL_POST_2010.zip')"
python -m zipfile -e data/raw/FLAT_RCL_POST_2010.zip data/raw
python -c "from pathlib import Path; p = Path('data/raw/FLAT_RCL_POST_2010.txt'); assert p.is_file(), f'missing {p}'; print(p.resolve())"
```

The archive may be deleted after extraction. NHTSA documents the flat-file
columns in [`RCL.txt`](https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt) and lists
the recall downloads on its
[`NHTSA Datasets and APIs`](https://www.nhtsa.gov/nhtsa-datasets-and-apis)
page. No API key is required.

NHTSA updates this archive regularly, so a fresh download can contain records
added after the committed experiment results were generated. The archive is a
post-2010 recall corpus; it is not a fixed 2010--2025 model-year snapshot.

`python run.py data` is a separate, legacy downloader for vehicle-specific API
responses covering Honda Civic, Accord, and CR-V model years 2018--2022. It
writes individual JSON files and does **not** reconstruct the corpus used by the
RAG experiments.

## Setup

Requires Python 3.10 or newer.

1. Clone the repository:
   ```
   git clone https://github.com/aaj013-creator/dsc180a-llm-wiki-vs-rag.git
   cd dsc180a-llm-wiki-vs-rag
   ```

2. Create and activate a virtual environment:
   ```
   python3 -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

4. Set your Groq API key as an environment variable:
   ```
   export GROQ_API_KEY="your-key-here"
   ```
   Alternatively, the RAG, aggregate-LLM, and grading scripts load
   `GROQ_API_KEY=your-key-here` from a `.env` file in the repository root.
   `.env` is excluded by `.gitignore`.
   Never commit API keys to the repository.

## Reproducing Results

Download and extract `FLAT_RCL_POST_2010.zip` as described in
[Getting the Data](#getting-the-data). Before running a RAG experiment, verify
that this path exists:

```
data/raw/FLAT_RCL_POST_2010.txt
```

### Run the baseline and dense RAG

Convert the question set, then run and grade the LLM-only baseline:

```
python scripts/convert_questions.py
python -m src.baseline --questions data/evaluation/questions.json --output results/baseline_results_new.json
python scripts/grade.py results/baseline_results_new.json
```

Dense RAG uses Ollama for embeddings. Install Ollama, start it, and pull the embedding model:

```
ollama pull nomic-embed-text
```

Then run and grade dense RAG:

```
python -m scripts.run_rag --questions data/evaluation/questions.json --output results/rag_dense_results_new.json
python scripts/grade.py results/rag_dense_results_new.json
```

The first dense run embeds every campaign document, which can take 10 to 30 minutes on a laptop. The embeddings are cached in `data/processed/` and reused afterward. Our saved results are `results/baseline_results_graded.json` and `results/rag_results_graded.json`.

### Test BM25 keyword search

Run the offline BM25 retrieval tests from the repository root:

```bash
python -m pytest tests/test_rag_bm25.py
```

These tests use synthetic recall documents to check tokenization, campaign ID
normalization, deterministic ranking, and document/ID alignment. They do not
require the NHTSA corpus, a Groq API key, Ollama, or cached dense embeddings.

To test BM25 in the full question-answering pipeline, first download the NHTSA
corpus and configure `GROQ_API_KEY` as described above, then run:

```bash
python -m scripts.run_rag --retriever bm25 --questions data/evaluation/questions.json --output results/rag_bm25_test_results.json
python scripts/grade.py results/rag_bm25_test_results.json
```

The first command saves the generated answers, ranked campaign IDs, and BM25
scores. The second saves the evaluation to
`results/rag_bm25_test_results_graded.json`. BM25 does not use Ollama or the
dense embedding cache. Choose a different `--output` path for another run, or
pass `--overwrite` if you intentionally want to replace the specified result.

### Compare chunking strategies

Start Ollama and pull the embedding model with `ollama pull nomic-embed-text`.
The evaluator runs all nine strategies on the 39 questions by default. Use
`--strategies` to select a subset or `--context-chars` to change the default
6,000-character context budget.

```sh
python run.py eval-chunking
python run.py eval-chunking --strategies campaign vehicle
```

Add `--generate` to generate and grade answers. The default generator and
the judge use Groq and require `GROQ_API_KEY`. To reproduce the saved answer
run, pull the local generator with `ollama pull gpt-oss:20b` and run
`python run.py eval-chunking --generate --generator ollama`. The judge still
uses Groq. To fill in missing grades from an interrupted judging session,
pass the run's JSON file to `python run.py eval-chunking --regrade`.

The saved retrieval and answer runs are in `results/chunking_eval_retrieval_39q.json`
and `results/chunking_eval_answers_39q.json`. Each has a CSV summary with the
same basename. New runs choose an unused output name by default and reuse
embeddings cached in `data/processed/embeddings/`.

### Pandas-assisted answer generation

This experiment is **predefined aggregation supplied to the LLM**. It runs only
the five aggregate questions, `q25`, `q30`, `q31`, `q32`, and `q33`, from
`data/processed/questions.csv` (or `data/questions.csv` when that path exists).
The CSV must contain `id`, `question`, `task_type`, `gold_answer`, and
semicolon-separated `source_records` columns. Other aggregate IDs are rejected
so a changed question set cannot silently use the predefined mapping.

`scripts/run_aggregate_llm.py` reuses `load_recalls` and `count_campaigns` from
`aggregate_answers.py`. It counts distinct vehicle recall campaigns for the
2019 Honda CR-V, Civic, and Accord, counts Honda campaigns reported in 2023,
and supplies the three model counts for the comparison question. The notebook's
component-ranking example is outside this five-question evaluation.

The prompt contains the question, computed counts, filters, and supporting IDs.
Reference answers and reference IDs from the CSV are included only in saved
grading metadata, never in generation prompts. The shared Groq client uses the
same default model and generation settings as the baseline and RAG experiments.

From the repository root, with the project environment activated:

```bash
python -m unittest discover -s tests -p 'test_aggregate_llm.py' -v
python -m scripts.run_aggregate_llm --questions data/processed/questions.csv
python scripts/grade.py results/aggregate_llm_results.json
```

Generation saves `results/aggregate_llm_results.json` in the existing RAG format,
with additional `evidence` and `prompt` fields and dataset/code fingerprints.
Grading saves `results/aggregate_llm_results_graded.json`. Generation refuses to
replace existing files; choose a new `--output` path for another run and ensure
its corresponding `_graded.json` does not already exist before grading.
Missing credentials or inference failures stop generation without writing a
partial results file. The local-snapshot regression test expects counts of
8, 4, 6, and 19; a newer dataset can change them.

Compare correctness only on these same five IDs in the baseline, dense RAG,
BM25, and aggregate-LLM graded files. The experiment measures answer generation
with predefined computed evidence, not autonomous query generation. The existing
grader uses supplied `retrieved_ids` for its citation metrics, so those metrics
measure evidence coverage rather than whether the answer actually cites each ID.

## Status

Quarter 1 is complete. Quarter 2 will compare adaptive query routing, factual knowledge consolidation, and question decomposition on an expanded benchmark.

## AI Use and Contributions

Generative AI tools, including Claude and OpenAI Codex, were used to assist with project planning, code generation, debugging, and documentation.

**Human contributions:** Team members selected the research problem and NHTSA recall dataset, established the project scope, made implementation decisions, reviewed AI-generated code, configured the development environment, and tested the resulting implementations. Team members are responsible for validating the project's methodology, results, and conclusions.

**AI contributions:** ChatGPT and Claude assisted with project planning, technical guidance, and report drafting. Claude also assisted with the evaluation question set, grading script, and batch RAG runner. Codex assisted with repository inspection, implementation, error handling, and automated tests. AI-generated outputs were reviewed and tested rather than assumed to be correct.

More detailed records of AI-assisted development, including prompts, modifications, and verification procedures, are maintained in `AI_USE.md`.
