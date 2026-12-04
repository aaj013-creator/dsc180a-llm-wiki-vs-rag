# Grounding LLMs in Vehicle Safety Data: RAG vs. an LLM-Only Baseline

DSC 180A Capstone, Quarter 1 Project
Mentor: Ryan Lingo (99P Labs)
Team: Aarushi Jain, Ryan Tang, Shawn Cheng, Henry Liu

## Overview

Large language models (LLMs) can answer many general questions, but answering questions about a specific domain requires access to external knowledge. This project compares two ways of answering questions about vehicle safety recalls published by the National Highway Traffic Safety Administration (NHTSA):

1. LLM only: the model answers from its own knowledge, with no access to the recall records (baseline)
2. Naive RAG: recall records are chunked and embedded, and the most relevant chunks are retrieved and passed to the model for each question

We evaluate both systems on two tasks:

- Single-record lookup: questions answered by one recall
- Cross-record synthesis: questions that require combining information across several recalls

This baseline comparison sets up future work on more structured approaches, such as LLM-maintained knowledge bases, for reasoning over records that change over time.

## Evaluation Scorecard

| Metric | Description |
| --- | --- |
| Answer correctness | Scored by an LLM judge, spot-checked by hand |
| Groundedness | Whether the answer cites the correct recall records |
| Abstention | Whether the system says it does not know on unanswerable questions |
| Cost | Tokens used per question |

The evaluation question set is in `data/processed/questions.csv`. Each question includes a task type, a gold answer, and the NHTSA campaign numbers that contain the answer.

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

Requires Python 3.9 or newer.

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

4. Set your LLM API key as an environment variable:
   ```
   export LLM_API_KEY="your-key-here"
   ```
   Never commit API keys to the repository.

## Reproducing Results

Download and extract `FLAT_RCL_POST_2010.zip` as described in
[Getting the Data](#getting-the-data). Before running a RAG experiment, verify
that this path exists:

```
data/raw/FLAT_RCL_POST_2010.txt
```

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

## Status

This project is in progress. Current stage: data collection, evaluation question set, and baselines.

## AI Use and Contributions

Generative AI tools, including Claude and OpenAI Codex, were used to assist with project planning,code generation, debugging, and documentation.

**Human contributions:** Team members selected the research problem and NHTSA recall dataset, established the project scope, made implementation decisions, reviewed AI-generated code, configured the development environment, and tested the resulting implementations. Team members are responsible for validating the project's methodology, results, and conclusions.

**AI contributions:** ChatGPT assisted with project planning and technical guidance. Codex assisted with repository inspection, implementation, error handling, and automated tests. AI-generated outputs were reviewed and tested rather than assumed to be correct.

More detailed records of AI-assisted development, including prompts, modifications, and verification procedures, are maintained in `AI_USE.md`.
