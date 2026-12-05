# AI Usage Log

## Aarushi Jain

Tool: Claude (Anthropic)

### How I used AI

I used Claude as a coding assistant while setting up the repository and data pipeline. I chose the dataset and project scope with my team, ran all code myself, checked the output at each step, and fixed issues before committing. 

- Repository setup: help with the folder structure, .gitignore, and requirements.txt
- README.md: drafting the setup and reproducibility instructions, which I updated as our project plan changed
- src/download_data.py and run.py: help writing the script that downloads recall and complaint data from the public NHTSA API. I ran it and verified the downloaded record counts.
- notebooks/view_recalls.py: help writing a small script to print recall records in a readable format
- data/processed/questions.csv: I used the viewer script to read the 2019 Honda CR-V recall records, and used Claude to help turn them into evaluation questions with reference answers and campaign IDs. I checked the file loads correctly.
- Report: help drafting and revising the abstract to match our team's scope, and formatting the report in LaTeX

### Prompts

1. "ok lets write" (README draft)
2. "lets switch the dataset to this: https://www.nhtsa.gov/nhtsa-datasets-and-apis"
3. "what is this for" (explaining requirements.txt, .gitignore, and the virtual environment)
4. "i didnt paste the download script this is my last step so far" (download script)
5. [Shared recall records from terminal output] (drafting evaluation questions)
6. "ok also lets complete the download script we have" (run.py)
7. "lets chnahge the readme while we are at it. also give a title"
8. "ok update my abstract to match my teams new porject plan"
9. "this is the templete given give me the updated latex code"

### Where I changed the AI's suggestions

- I switched the dataset from the AI's suggestion (99P Labs blog posts) to NHTSA recall data.
- The AI's first abstract described a three-system project that did not match our team's plan, so I had it revised to match our literature review.


### Update: November 10 to 12, 2026

I used Claude as a coding assistant to run our experiments. I ran every script myself, checked the output at each step, and fixed issues before committing.

- scripts/convert_questions.py: converts our question CSV into the JSON format the baseline expects, keeping gold answers and source records for grading
- scripts/show_results.py: prints model answers next to gold answers so I could check results by hand
- scripts/grade.py: grades results on correctness (using an LLM judge), abstention, retrieved recall IDs compared to gold IDs, and token cost. I tested the judge on answers with known scores (correct, partial, wrong) before using it.
- scripts/run_rag.py: runs Shawn's RAG code on every question in one batch and saves which recall IDs were retrieved. It reuses his functions without changing them, and uses the same model and settings as the baseline so the comparison is fair.
- data/processed/questions.csv: replaced q10 after realizing it became answerable once we moved to the full recall corpus. Added q11 to q27 covering new question types (lookup without an ID, two-hop, comparison, filtered list, counting, unanswerable), based on our mentor's feedback and the MuSiQue paper he shared. Answers were taken from recall records I printed from our data, and I checked the dates and counts against the full NHTSA data file with pandas.

Where I checked or changed the AI's work:
- I hand-checked RAG answers. For q09, I confirmed the judge's partial score was right: the model mixed a fuel tank recall into the fuel pump recall's history.
- I verified the answer key for q21, q23, q24, and q25 against the full data file before running experiments.

### Update: November 12 to December 4, 2026

During this stretch I used Claude as a helper for writing and planning. I ran all the experiments myself and checked every number against our results files and the recall data.

- Evaluation set: I expanded data/processed/questions.csv from 27 to 39 questions. Claude suggested candidate questions, and I verified the counts, dates, and campaign lists against the NHTSA data with pandas. I replaced the ones that didn't hold up, like q10.
- Experiments: I reran the baseline and dense RAG on all 39 questions and graded them with scripts/grade.py.
- Q1 report: Claude helped draft parts of my sections (evaluation set, systems, grading, baseline vs dense results, EDA, discussion, conclusion, and appendix). I edited them and checked them against our results and my teammates' sections.
- README: Claude helped me update the overview and run instructions. I confirmed the retriever default in scripts/run_rag.py.
- Q2 proposal and plan: Claude reviewed the proposal against the rubric and helped draft the weekly plan, which I reworked after team feedback.
- Elevator pitch: Claude helped me outline talking points, and I practiced and delivered the pitch in my own words.

---

## Ryan Tang

I used ChatGPT to proofread and revise sections of the Quarter 1 Report and Quarter 2 Proposal. I used CODEX to implement some parts of the baseline LLM and keyword search. I also used it to merge and debug. When it comes to generating code, I was satisfied with generated responses, so I haven't yet needed to change any of AI's suggestions. For work on the report and draft, I spent time further revising and editing ChatGPT's responses for clarity and brevity.

## Prompts (ChatGPT)

Attached is a draft of a literature review for my Capstone project comparing Retrieval Augmented Generation (RAG) to parametric LLM. Proofread for grammar and tone, reorganize to make it flow properly, and help properly format the attached sources.

Attached is a draft of the first section of my Quarter 2 Proposal. Also attached is the rubric and requirements for the proposal. Proofread for grammar and tone, reorganize to make it flow properly, and help properly format the attached sources.

(I essentially continued with similar prompts after completing a written section of the Q1 report or Q2 proposal)

Attached is the results after running experiments on a baseline LLM, dense RAG, and keyword search (BM25) implementation. Format these results as a table in LaTeX that can be easily copy and pasted into our Overleaf document.

## Prompts (Codex)

### Prompt 1

I am currently responsible for implementing the LLM-only baseline for our capstone. I want to understand the implementation and be able to explain every major design decision. I'm working on a new branch 'baseline,' but we should base the implementation on the stuff in the branch 'rag'.

Please help me implement a minimal, reproducible LLM-only baseline.

Requirements:
1. Reuse the existing Groq generation approach and openai/gpt-oss-20b model.
2. Create a reusable src/llm.py module for model inference.
3. Create src/baseline.py to run questions through the LLM without retrieval.
4. Read evaluation questions from a JSON file.
5. Save responses, model settings, latency, and token usage to results/.
6. Use environment variables for API credentials.
7. Make model generation settings explicit.
8. Avoid any Ollama, embeddings, RAG retrieval, or NHTSA data dependencies in the baseline.
9. Add a minimal test using a mocked Groq client that does not make paid API calls.
10. Provide clear instructions for running the baseline.
Important:
- Do not modify the existing RAG notebook or other teammates' files.
- Explain the proposed implementation before writing code.
- Implement incrementally so I can review each file and understand it.
- Avoid adding unnecessary dependencies or frameworks.
- Do not run paid API calls without my approval.
- Do not commit or push changes automatically.
Start by showing me the design of the two modules, the evaluation question format, and the proposed command to run the baseline. Then wait for my approval before making changes.

Also, you'll probably need to update the environment and requirements.txt to include the Ollama stuff. Please install all necessary dependencies onto my computer.

### Prompt 2

I've approved src/llm.py and want to test it with a real Groq inference request.

Please create a minimal scripts/smoke_test_llm.py that:
1. Imports and uses our existing GroqLLM and GenerationSettings classes.
2. Sends one simple automotive recall-related question.
3. Prints the response, model name, latency, and token usage.
4. Reports API failures clearly without exposing credentials.
5. Uses the GROQ_API_KEY environment variable.
6. Does not use retrieval, NHTSA files, embeddings, or Ollama.
Use the actual interfaces from src/llm.py, not guessed method signatures.

Do not modify src/llm.py or the RAG notebook. Do not make the API request yourself. Show me the script and the exact command needed to run it locally.

### Prompt 3

Our first live Groq smoke test reached the API successfully, but returned empty answer text.

Results:
- Model: openai/gpt-oss-20b
- Latency: 2.384 seconds
- Prompt tokens: 84
- Completion tokens: 1024 (exactly our configured limit)
- Answer: empty
I think GPT-OSS exhausted the completion-token budget on reasoning before generating its final answer.

Please:
1. Inspect how src/llm.py handles GPT-OSS reasoning and response content.
2. Check and report the response's finish_reason and available reasoning-token usage.
3. Add configurable reasoning_effort="low" and increase max_completion_tokens to 4096 for our next test.
4. Ensure a response with empty final content is explicitly identified, rather than treated as a successful answer.
5. Preserve our structured error handling and existing tests.
Make only the necessary changes, explain them, and don't make API calls yourself.

### Prompt 4

I am on branch 'baseline' and want to merge into main. Please stage the right commits for me to merge into main, making sure everything stays intact and there are no conflicts. For right now, I am not concerned with keeping all code intact and making sure code isn't redundant.

### Prompt 5

Implement BM25 keyword retrieval as an alternative to the existing dense retriever, following your architecture review.

Scope:
1. Add rank-bm25 to requirements.txt.
2. In src/rag.py, implement a deterministic tokenizer, build_bm25_index(docs), and BM25 retrieval with ranked indices and scores.
3. In scripts/run_rag.py, add --retriever {dense,bm25}, defaulting to dense.
4. Reuse build_docs() for BOTH retrievers. Use doc["id"] directly for campaign IDs rather than separately reconstructing their order.
5. Keep the current document text, search_document: prefix in context, top_k=5, RAG prompt, Groq model, generation parameters, and evaluation question set unchanged.
6. Ensure the BM25 path never calls Ollama or loads embeddings.npy.
7. Add retrieval method, scores, ranked IDs, and relevant retrieval configuration to the output metadata.
8. Ensure BM25 and dense runs write to distinct result files, with no accidental overwriting.
9. Add unit tests with small synthetic recall documents. Include campaign IDs, hyphenated/abbreviated ID variants, deterministic ranking, ID/document alignment, and fewer-than-k cases.
10. Do not modify notebooks/eda.ipynb or unrelated files.

Important:
- Avoid changing the existing dense algorithm or fixing its missing search_query: prefix during this experiment.
- Handle queries with no matching terms deterministically and document the behavior.
- Do not add aggressive stopword removal, stemming, LLM query rewriting, or metadata boosting.
- Do not fabricate or silently substitute a different recall corpus if the real data is missing.

After implementation:
- Run the offline tests.
- Show the files modified.
- Explain the exact commands for running BM25 retrieval and full generation.
- Explicitly identify anything you could not test because the real corpus is missing.

Proceed with implementation now.

### Prompt 6

I want to merge my BM25 keyword RAG implementation into main for our DSC 180A capstone project.

Please inspect the repository and perform the merge carefully.
Context
My branch implements BM25 as an alternative retrieval method alongside the existing dense RAG system.

The implementation previously included:
- src/rag.py: BM25 retriever and tokenization logic.
- scripts/run_rag.py: --retriever {dense,bm25} CLI argument.
- requirements.txt: rank-bm25==0.2.2.
- tests/test_rag_bm25.py: BM25 tests.
The BM25 implementation should support the same existing RAG question-answering pipeline, generation model, output metadata, and evaluation scripts.

Other teammates have been working on separate rag (chunking experiments) and aggregate-answers branches. Do not merge either of those branches as part of this task.
Step 1: Inspect the repository
1. Check the current branch, working tree, available branches, and recent commit history.
2. Identify which branch contains my BM25 implementation. Do not assume its name.
3. Compare that branch against main, using the merge base to identify the actual changes.
4. Check whether any of the BM25 functionality has already been incorporated into main.
5. Identify unrelated changes that should not be included.
Do not discard or overwrite any uncommitted work.
Step 2: Integrate BM25 into main
Integrate only the BM25-related changes into main, preserving all existing functionality.

Requirements:
- Dense retrieval must continue to work.
- BM25 should be selectable using --retriever bm25.
- Dense retrieval should remain the default unless there is a compelling compatibility reason to change it.
- BM25 should not require Ollama or precomputed embeddings.
- Preserve existing question formats, generation settings, and result metadata.
- Include the necessary dependency and tests.
- Avoid unrelated refactoring or changes to the evaluation dataset.
- Do not merge chunking experiments or aggregate-query implementations.
Choose the safest integration method based on the branch history (merge, cherry-pick, or targeted changes). Explain the choice briefly.

If there are conflicts, resolve only those that are straightforward and clearly related to this integration. Stop and explain any substantial or ambiguous conflicts rather than guessing.
Step 3: Validate
Run the relevant tests, including:
python -m pytest tests/test_rag_bm25.py tests/test_baseline.py
If appropriate, also run the complete test suite.

Verify that:
1. The BM25 CLI option is available.
2. The default dense retrieval path remains intact.
3. The BM25 retriever can be constructed without contacting Ollama.
4. Existing baseline functionality is unaffected.
5. No experiment results, evaluation questions, or raw data were overwritten.
Avoid live API calls or rerunning expensive experiments.
Step 4: Commit locally
Once the integration is validated:
1. Create a descriptive commit on main, such as Integrate BM25 keyword retrieval into RAG pipeline.
2. Inspect the final diff and confirm only intended changes were introduced.
3. Report the commit hash, tests run, and any remaining concerns.
Do not push to the remote repository. I will review the changes and push them myself.
Final report
Summarize:
- Which branch contained BM25.
- Which files were merged or modified.
- Whether the integration was successful.
- Which tests passed or failed.
- Whether dense retrieval remains backward-compatible.
- Any potential conflicts with the teammates' work.

---

## Shawn Cheng

Tools: Claude, Codex

### How I used AI
- I used Claude to help me write the introduction section of our checkpoint report. I provided it with the project details, and it helped me draft a well-structured introduction. I also used Claude Code to analyze our code repository and provide insights for improving the introduction section. I then used Codex to refine the draft introduction section, ensuring it followed research report writing quality and addressed any gaps or issues.
- I also used Claude Code to help me migrate the code for the RAG implementation from a Jupyter notebook to a Python script.
- Claude Code also helped with exploring and implementing different chunking strategies for the RAG implementation.
- For explaining the chunking and aggregation methods in our report, I used Codex to help draft the writeups, and also had it proofread our report for errors and inconsistencies.

## Prompt Log

### 1. Report Introduction Draft (Claude)
```markdown
Could you help me draft an introduction section for my capstone project's checkpoint report? More details are attached here: https://dsc-capstone.org/2026-27/assignments/projects/q1/. Basically, as part of our first checkpoint, we have to submit our code and some sections of the report. I've been tasked with working on the introduction section. You can also look here for expections on LaTeX: https://dsc-capstone.org/2026-27/assignments/methodology/05/#introduction. You can look in the attached folder for my code progress so far; I've been tasked with coding a basic RAG implementation, which is finished. We are building off of a LaTeX template file, you can view the template file here: https://www.overleaf.com/project/6aebbf7d6d25db6076c5e1c. The current README.md is slightly outdated, but I've attached our current one.

So as a summary, for our checkpoint we are comparing how LLMs perform on an LLM-only baseline vs. with RAG on NHTSA data. With all of this information, could you draft an introduction section for our LaTeX report? I don't think it needs to be too long, but it should discuss the main points of our project and what we're trying to achieve. Use the tone and language style that are often seen in research papers and scientific reports. Let me know if anything is unclear or if you have any questions whatsoever.
```

### 2. Ask Claude for a prompt to give Claude Code (Claude)
```markdown
Can you output what you need as a prompt to Claude Code? I'll have it look through the repo and hopefully find what you need.
```

### 3. Update the draft from Claude Code's findings (Claude)
```markdown
I pasted Claude Code's report, please take a look and update the draft introduction section based on what it found. The report is below.
```

### 4. Refine draft introduction section (Codex)
```markdown
I am writing the introduction section for my capstone project report. You can find details here: https://dsc-capstone.org/2026-27/assignments/projects/q1/. I have attached what I have so far.

I've also attached feedback from my peer on some parts of the writing. Could you help polish up the wording in the report and ensure it follows research report writing quality and fix up and fix any issues and gaps in this section? Let me know if you need anything from me.
```

### 5. Migrating rag.ipynb to rag.py (Claude Code)
```markdown
Could you help me migrate the code from @notebooks/rag.ipynb to @src/rag.py ? I just want to move the code over from the notebook to an actual Python file, the logic and functionality should stay the same. I've already moved over most of the code, but I'm not sure it runs correctly, and probably some of the code can be better formatted / organized. If some code needs to be put into functions or rearranged for the Python script to run successfully that's fine too, just let me know what needs adjusting.
```

### 6. Chunking strategies (Claude Code)
```markdown
I'd like to implement a few different chunking methods in @src/rag.py  and be able to evaluate and compare the chunking methods to see if the way data is chunked can improve the accuracy of the LLM when answering questions with RAG. Currently, there is just one chunking approach, which is building a document for each recall campaign. I want to implement multiple chunking methods, such as semantic chunking, recursive chunking, adaptive chunking, etc. and be able to compare these chunking methods against each other when the LLM is evaluated on our question set. Please explore and look into different chunking approaches that can be implemented here that could improve the accuracy of the LLM with RAG.
```

### 7. Chunking and Aggregation Report Writeup (Codex)
```markdown
I've attached a work-in-progress PDF of our project report that my team is working on in Overleaf. Please take a look through it. Would you be able to explore and take a look through the project code and help me draft up writeups for sections 2.4 Chunking and 2.5 Aggregation? Please follow the writing style and language of the report.
```

### Testing
- I ran the code in `rag.py` and verified that it produces the same output as the original notebook.

### Where I changed the AI's suggestions
- I changed the docstrings in `rag.py` to be more concise and clear, while keeping the same meaning. I also removed some unnecessary comments that were not relevant to the code's functionality.

---

## Henry Liu

Tools: Codex, Claude (Anthropic)

### How I used AI
- Environment and imports: Codex wrote the imports cell; I created the virtual environment and selected the kernel myself.
- Data loading: Codex wrote the 29-column schema and loader from NHTSA's `RCL.txt`.
- CAMPNO counts, report-year chart, missing-value and placeholder checks: Codex wrote the code; Claude suggested the checks and an earlier version of the code.
- Duplicate-record checks and dataset overview: Codex wrote the cells and tables.
- Advisory-flag cells (`DO_NOT_DRIVE`, `PARK_OUTSIDE`): code suggested by Claude.
- Notebook structure: Claude suggested the section order and which cells to move; I reorganized the notebook.
- Codex also drafted explanatory Markdown for the dataset overview and duplicate-check tables. Claude suggested commentary wording. I reviewed and edited the interpretations
- Codex implemented the pandas-assisted LLM runner, added tests, updated the README, and executed generation and grading. Codex also helped draft and refine the aggregation methods, results, and limitations text.

### Prompts
Codex: 
- Help me edit the ipynb so that I have the proper imports
- Help me load the dataset
- Help me load the dataset using the RCL.txt file given from the NHTSA stating what values are contained within the recall dataset. Since the txt file with the data doesn't have a header, we would need to populate it with the values from this file
- Now that we have the data loaded, provide me code blocks in the following order:
    1. The number of unique NHTSA Recall Numbers (CAMPNO) and how many are null (Null values are generally unusable for us in this case since a recall should be associated with a year)
    2. A graph showing the distribution of the recall years (taking the first 4 digits of each RCDATE) so that we can better understand the years that the dataset actually spans and the distribution of recalls
    3. A check on the number of missing values and placeholders: YEARTXT uses 9999 for unknown or N/A (common for equipment and tire recalls). Check for other sentinel values.
- Add cells to my notebook that check for duplicate records in recalls_df, with the results in tables. Don't modify recalls_df.
    1. Summary table with one row per check: total rows, unique RECORD_ID, duplicated RECORD_ID rows, fully duplicated rows (all 29 columns), unique CAMPNO, and rows duplicated on the key [CAMPNO, MAKETXT, MODELTXT, YEARTXT, COMPNAME]. Include count and % of total rows for each.
    2. Rows-per-CAMPNO table (describe with 50/90/99th percentiles) plus the top 10 CAMPNOs by row count.
    3. If any fully duplicated rows or duplicated keys exist, show a sample of up to 10 (sorted so duplicates sit together). If none, say so. Add a short markdown cell after each table saying what the output shows and what it does not establish. Treat NA values as equal when detecting duplicates.
- Help me write the dataset overview, where you include 
    1. Dataset shape: rows and columns so that we can understand the scope that we are working with so we don't run into memory issues later
    2. Column inventory: one table with each column’s loaded dtype, non-null count, nunique, and the intended type (identifier, date, numeric, categorical, free text)
- Help me write a python script aggregate_answers.py that is organized into the main functions of: `def load_recalls(path)`, `def count_campaigns(df, ...)`, `def top_components(df, year)`, `main`.
- Add a "pandas-assisted answer generation" experiment for the 5 aggregate questions.
    Setup
    - Read aggregate_answers.ipynb for the counting rules, but reuse the functions in aggregate_answers.py (load_recalls, count_campaigns, top_components). Don't reimplement them or run the notebook.
    - Copy the output schema from scripts/run_rag.py / results/rag_results.json and reuse the existing Groq client. Confirm the 5 aggregate question IDs from data/questions.csv (notebook suggests q25, q30-q33) and tell me if they differ.

    Task
    1. Create scripts/run_aggregate_llm.py. For each aggregate question, run the matching pandas function to get the count and supporting campaign IDs (hardcoded question-to-function mapping is fine; comment it).
    2. Prompt the LLM with the question plus the computed count and IDs. Tell it to answer using only those results and cite the IDs.
    3. Save results/aggregate_llm_results.json in the same format as rag_results.json, with the evidence and prompt included as extra fields.
    4. Run scripts/grade.py on it and save the graded file following the existing *_graded.json naming.

    Rules
    - Never put reference answers or gold IDs from questions.csv into a prompt. They are for grade.py only.
    - Don't print GROQ_API_KEY or modify existing result files.
    - Add one test that the computed counts match the notebook (CR-V 8, Civic 4, Accord 6, Honda 2023 reports 19).
    - Finish with a score table: baseline, dense RAG, BM25, this run. Label it "predefined aggregation supplied to the LLM."

    If you can't reach the Groq API or GROQ_API_KEY isn't set, don't work around it. Finish the code and tests, then give me the exact commands to run generation and grading myself.

Claude:
- What I should be looking for in EDA
- For duplicate information would it be better to have a table showing the nunique or a chart?
- Tell me exactly which cells need to move where (Asking for advice on how to reorder sections so that labels are accurate)


### Testing
- Restarted the kernel and ran all cells to see if code actually ran properly
- Cross checked listed information with NHTSA's provided data information file for recalls
- Codex ran the full repository test suite, with all 38 tests passing. Aggregation checks included the expected counts, exclusion of reference fields from generation prompts, and output-file protection. The live generation and grading run completed successfully on all five questions.

### Where I changed the AI's suggestions
- Rewrote the notebook’s markdown commentary where I disagreed with the AI’s interpretation or saw a bigger takeaway elsewhere, such as the high missingness of RPNO
- Chose the section order and heading names myself, using Claude’s suggestions as a starting point.
- I questioned whether the 100% score established improved model reasoning and refined the interpretation to focus on generation using predefined computed evidence. 
- I flagged the missing reference campaign IDs for q32 and q33 and removed my personal filepath from the saved results metadata.
