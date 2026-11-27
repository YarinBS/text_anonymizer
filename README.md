# Text Anonymizer

Text Anonymizer de-identifies clinical free text (Hebrew and English) with a local language model. The model finds the personal details in each note (names, IDs, ages, dates, places), and fixed rules replace them with placeholders such as `[REDACTED_PATIENT_NAME]`. Nothing is sent to an external service.

What is removed, what is kept and what risks remain, for reviewers of the output: [DEIDENTIFICATION.md](DEIDENTIFICATION.md). Step-by-step model evaluation on a Windows/Ollama machine: [EVALUATION.md](EVALUATION.md).

## Repository layout

| Path | Contents |
|---|---|
| `src/main.py` | the pipeline flow only (entry point) |
| `src/utils.py` | model loading, the prompt and JSON schema, extraction (vLLM or Ollama), replacement, and the pipeline's input/output helpers (input loading, structured dates, `age_at_visit`, shareable file, saved extractions) |
| `src/redaction.py` | placeholder-safe replacement and the regex backstop |
| `src/date_shift.py` | dates in the text → offsets from the visit date |
| `src/evaluate.py`, `src/eval_injection.py` | model evaluation (below) |
| `scripts/audit_output.py` | counts possible PII left in an output file (counts only, never text) |
| `config/config.yaml` | settings shared by every hospital (model, vLLM/llama.cpp) and `HOSPITAL_CONFIG`, which picks the hospital file |
| `config/rambam.yaml` | config for the Rambam data (every switch on) |
| `config/hy_injections.yaml` | config for the HY injection notes (every switch on, dates kept) |
| `tests/` | unit tests, synthetic text only |
| `src/legacy/` | earlier scripts, not used by the pipeline |

## How the pipeline works

`src/main.py`:

1. **Sorts the text cells** of every configured column (`split_text_cells` in `src/utils.py`; the log gives the counts):
   - at most 1 character (spaces not counted): not sent to the model, copied to the output as it is (a design decision: one character alone is treated as not identifying);
   - a letter, or no letter but 7-10 digits in total (most likely an ID or a phone number, e.g. `052-123-4567`): sent to the model;
   - other number-only cells (e.g. `0.5`, `6/9`, a 12-digit `+972` phone): not sent to the model, but they go through the fixed rules of step 4 (dates, regex backstop), so test results are kept and dates, phones and valid IDs are still replaced. Without `DATE_MODE: visit_offset` and `REGEX_BACKSTOP` they are copied unchanged.

   Non-text cells get an empty output. Each distinct text goes to the model once, and every copy of it gets that answer.
2. **Extracts** the PII of each note with the model, for all columns first. The answer must follow a JSON schema (`MedicalInformation` in `src/utils.py`) in which every key is required. A note whose prompt is too long, or whose answer is cut off or is not valid JSON, counts as failed. With Ollama, each answer is saved as it arrives, so a stopped run can continue (see "Stop and continue" below).
3. **Counts words over the whole input** (only with `REGEX_BACKSTOP`): the common words and the doctor-name words used by the doctor-title rule (`build_name_stats` in `src/redaction.py`). The counts stay in memory; they are never written.
4. **Replaces** what was found, in this order:
   - dates (only with `DATE_MODE: visit_offset`);
   - the model's values: names, IDs, ages, places;
   - the regex backstop (only with `REGEX_BACKSTOP`).

   A failed note becomes `[ANONYMIZATION_ERROR]`, with no text kept.
5. **Writes** the output files (see Outputs).

The prompt (`get_system_prompt`) gives the model the PII categories, few-shot examples, an ophthalmology glossary (terms that are *not* PII), and the rule that every value must be an exact copy from the text. That rule matters, because replacement looks for that exact text.

### Placeholders

Every placeholder, and the date rules: [DEIDENTIFICATION.md](DEIDENTIFICATION.md). Failed notes become `[ANONYMIZATION_ERROR]`.

### Always-on rules (every config)

- The age is replaced only as a whole number. Plain string replacement also hit the same digits inside other numbers: with age 71, "VA 0.71", "6/71", "IOP 171" and "3.4.71".
- The ID keeps plain string replacement. It rarely collides with other numbers, and a missed ID would be a leak.
- Raw model answers and note texts are never logged. Logs hold row numbers only.

### Privacy switches

A run reads `config/config.yaml`, then the hospital file it names in `HOSPITAL_CONFIG` (`rambam`, `hy` or `hy_injections`). The hospital file holds the data, columns, switches and backend (`BACKEND`, `OLLAMA_CONFIG`); `config.yaml` holds the rest. A key may be in only one of the two files, otherwise the run stops: a switch turned on in `config.yaml` could not be silently undone by a hospital file. A switch left out counts as off, which keeps the original output format: dates stay in the text, and names are replaced by plain string matching.
- `config/rambam.yaml`: every switch on;
- `config/hy_injections.yaml`: every switch on except `DATE_MODE: keep`.

| Switch | Effect |
|---|---|
| `NAME_LISTS` | `patient_name` and `doctor_name` return every form of the name (lists), not one string. |
| `SAFE_TEXT_MATCHING` | Longest value first. Never edits inside a placeholder or a protected phrase (`PROTECTED_PHRASES` in `src/redaction.py`, e.g. "מסתם אחמד", "פארה פוביאלי"). Names of 3 letters or less must stand as a whole word, and Hebrew prefixes (ו ב כ ל מ ש ה) are kept; if that finds nothing, plain matching is used. Longer values tolerate extra spaces and Latin letter case. Names and places that the model extracted but that are ordinary words are not replaced: a lone letter, or a value made only of `NEVER_REDACT` words (e.g. "שב'", "בריאה", "מזריק"), numbers and single letters. |
| `REGEX_BACKSTOP` | After the model: phones (Israeli, +972), emails, URLs, 8–9 digit numbers with a valid Israeli ID check digit, and "בן/בת/גיל/age + number" (also with a decimal part, "בן 4.2"). A number followed by "." or "/" is still caught unless a digit follows. Then the doctor-title rule: the word after ד"ר, דר, פרופ', Dr. etc. (also with a prefix letter, e.g. לד"ר) is replaced unless it is a common word in this input (used ≥ 20 times, < 20% of them after a title); a surname prefix (בן, אבו, …) takes the next word too; a second word, or the word after `[REDACTED_DOCTOR_NAME]`, is replaced only if the model marked it as part of a doctor name in ≥ 2 notes. |
| `DATE_MODE` | `keep` (dates stay), or `visit_offset`: every date found becomes its distance from the row's visit date. Full dates the model missed are caught by a pattern (d/m/y with one separator, ISO y-m-d, "d month y"). Two-part shapes such as 6/9 or 21/18 are touched only if the model marked them as dates, because they are usually visual acuity or eye pressure. Needs `VISIT_DATE_COLUMN`. |
| `FLAGS_COLUMN` | Adds `<column>_deid_flags`, holding field names, never values: `unmatched:<field>` (a value not found in the text), `dropped:<field>` (a value skipped as an ordinary word), `backstop:<pattern>` (`phone`, `email`, `url`, `id`, `age`, `doctor`), `no_visit_date`, `anonymization_error`. |
| `SAVE_EXTRACTIONS` | Writes the model's raw answers to `<input>_extractions.jsonl`, each with a SHA-256 hash of its note. |
| `SHARE_COLUMNS` | Also writes `<input>_shareable.csv` with only these columns (an empty list writes no such file). Columns the run creates (`<column>_deidentified`, `<column>_deid_flags`) may be listed. |

Date rules (`visit_offset`): [DEIDENTIFICATION.md](DEIDENTIFICATION.md). Structured date columns without a configured format (`VISIT_DATE_FORMAT`, `BIRTHDATE_FORMAT`) are read day first, except ISO dates. A value that cannot be read stops the run.

## Requirements and installation

- Python 3.12. For vLLM: Linux with a CUDA GPU large enough for the model. For Ollama (e.g. Windows): an Ollama server.
- Exact package versions are in `requirements.txt`.

```bash
bash scripts/setup.sh                       # creates .venv and installs requirements.txt
# or, in an existing environment:
python -m pip install -r requirements.txt   # on Windows/Ollama: everything except vllm
```

## Configuration

With Ollama (both shipped hospital files), the model is the tag in `OLLAMA_CONFIG.MODEL`: `gemma4-26b-a4b-q3` in `rambam.yaml`, `gemma4-12b-q8` in `hy_injections.yaml`. Only vLLM needs a model path, in `.env` (template: `.env.example`) or in the environment:

```dotenv
MODEL_PATH=/path/to/hf-model   # vLLM only: a Hugging Face safetensors model
```

In the hospital file (`config/rambam.yaml` or `config/hy_injections.yaml`):
- `DATA_PATH`: the input CSV or TXT file (relative paths start at the repository root);
- `COLUMNS_TO_DEIDENTIFY`: the text columns (TXT input: exactly one name);
- `BACKEND`: `vllm` (with `VLLM_CONFIG`) or `ollama` (with `OLLAMA_CONFIG`);
- the privacy switches above.

**vLLM:**
- `tensor_parallel_size` is the number of GPUs.
- Notes whose prompt plus `max_tokens` exceeds `max_model_len` are not sent; they count as failed.

**Ollama:**
- The model tag goes in `OLLAMA_CONFIG.MODEL`, and the server should run with `OLLAMA_NUM_PARALLEL` equal to `NUM_PARALLEL`. On the Rambam 16 GB GPU both are `1` (more parallel slots do not fit in memory, see [EVALUATION.md](EVALUATION.md)).
- Keep `num_ctx` at 8192 or more. The prompt alone is about 3,000 tokens, and Ollama silently cuts longer prompts. The check on the reported prompt length is only partial.
- Prompt caching is automatic (vLLM: `enable_prefix_caching`). The fixed system prompt comes first and the note last, so from the second note on only the note is processed again; keep that order when editing the prompt.

## Usage

```bash
python src/main.py   # settings: HOSPITAL_CONFIG in config/config.yaml, then DATA_PATH etc. in that hospital file
```

To re-apply replacement without the model, set `REUSE_EXTRACTIONS: <input>_extractions.jsonl` in the hospital file (set it back to `null` afterwards; the run logs it at the start). It uses the saved model answers. A row whose text changed since then (different hash) counts as failed, so a reordered file cannot pair a note with another note's answer. With it, a change to the replacement rules needs no model run.

With `RETRY_FAILED: true` as well, only the failed rows among the reused answers go to the model again (for example with a larger `num_ctx` after a prompt was too long). Run it on a copy of the input in a new folder: the merged answers are written to that folder's `<input>_extractions.jsonl`, and the run stops if that would overwrite the reused file.

### Running on the Rambam data

1. Install as above (on Windows without `vllm`), and set up Ollama with the model `gemma4-26b-a4b-q3` ([EVALUATION.md](EVALUATION.md), section 1).
2. Save the notes file as **CSV UTF-8** (Excel: "Save As" → "CSV UTF-8"). Another encoding stops the run at the start with a `UnicodeDecodeError`.
3. In `config/rambam.yaml`, replace the one `FILL_ME`: `DATA_PATH`, the full path to the notes CSV. The other keys are already set:

   | Key | Value | Change it if |
   |---|---|---|
   | `COLUMNS_TO_DEIDENTIFY` | `[Result]` | the text column has another name (names are case-sensitive) |
   | `VISIT_DATE_COLUMN` | the visit-date column of the export | the column has another name. A time after the date is fine; text dates become days from this date. |
   | `VISIT_DATE_FORMAT` | `null` (day first; ISO also read) | the dates are month first: set e.g. `"%m/%d/%Y %H:%M"`. With `null`, month-first dates are read wrongly and **without an error**. |
   | `BIRTHDATE_COLUMN` | `null` | the file has a birthdate column: setting it also removes a written date of birth that the model missed |
   | `SHARE_COLUMNS` | `[]`: no shareable file is written | you want a file that can leave the hospital (see Outputs) |

   The run stops before loading the model if a `FILL_ME` is left or a column is not in the file, and right after loading it if a visit date cannot be read.
4. Check that `config/config.yaml` says `HOSPITAL_CONFIG: rambam`, then run `python src/main.py`. The log shows progress every 50 notes, with an ETA.

   **Stop and continue (Ollama only).** Each answer is saved to `<input>_extractions.partial.jsonl` as it arrives. Stop with Ctrl+C (tested on Linux), by closing the window, or by a reboot. Then run the same command again: it reuses the saved answers whose note text is unchanged and sends only the other notes, and the failed ones, to the model. The saved answers are reused unchanged, so the final files match an uninterrupted run that got the same answers (tested with a fake model; not yet tested on the Rambam server). Don't change the model, `OPTIONS` or the prompt between the two runs: the run stops if they differ (delete the file to start over). The file is deleted when the run finishes.

   **Stop from another Windows account.** Create an empty `STOP.txt` **next to** the folder that holds the notes CSV, not inside it (notes in `D:\rambam\texts_1\notes.csv` → `D:\rambam\STOP.txt`; this needs write access to `D:\rambam\`). The run sends no new notes, saves the notes in progress, unloads the model from GPU memory (as `ollama stop` does) and exits with a log message. It writes no final files, and every run whose notes folder is at that level stops. The run never deletes `STOP.txt`: delete it before running again, otherwise the new run refuses to start.
5. Check the output: `python scripts/audit_output.py <input>_deidentified_final.csv`. Send only the audit's printed counts (no text). With `SHARE_COLUMNS: []`, every output file holds the original text (`_deidentified_final.csv`) or the PII (`_extractions.jsonl`): keep them all on the hospital machine.

### Outputs (written next to the input)

| File | Contents | Share? |
|---|---|---|
| `<input>_deidentified_final.csv` | every input column, in the same row order, plus `<column>_deidentified` (and `<column>_deid_flags`) | **no**: holds the original text |
| `<input>_extractions.jsonl` | the model's answers (`SAVE_EXTRACTIONS`) | **no**: holds the PII |
| `<input>_extractions.partial.jsonl` | Ollama only, while a run is not finished: the answers so far, to continue a stopped run | **no**: holds the PII |
| `<input>_shareable.csv` | only `SHARE_COLUMNS`. Raw text and birthdate columns are refused; the birthdate becomes `age_at_visit` and `AGE_COLUMNS` are top-coded (every age ≥ 90 → 90). | after review and `audit_output.py` |
| `logs/run_<time>.log` | progress and the row numbers of failed notes | no text |

For TXT input, each non-empty line is one record. If the model returns a different number of results than records, the run stops before writing. The final files are written only at the end of the run.

## Evaluation

### Model quality: `src/evaluate.py` (Ollama backend)

`src/evaluate.py` scores one Ollama model. It writes `results/eval_<model>_<time>.json` and `.txt`, with every example used. It scores the switches of the hospital file named in `HOSPITAL_CONFIG`; compare models only when they were scored with the same hospital config.

1. **Synthetic PII injection recall.** Real notes get injected PII of known value (`eval_injection.py`). The frozen set is in `data/eval_sets/`, so every model gets the same inputs. Recall = injected values the model returned / injected values, per category.
2. **Residual PII rate**, on the 100 annotated notes (`data/tagged_samples.json`): the share of ground-truth PII values still in the de-identified text.
   - A failed note counts all its PII as residual.
   - The age counts only as a whole number ("VA 0.71" is not a leaked age 71). Because of this rule, age residuals from reports before 2026-11-04 are not comparable.
3. **Token retention ratio**, on the same notes: the tokens kept, divided by the original tokens. Both counts are taken after removing the ground-truth PII and every placeholder, with one fixed tokenizer for all models (`TOKENIZER_PATH`).

Metrics 2 and 3 are given twice: with every field redacted (the original experiments), and with the pipeline default (dates kept).

```bash
python src/evaluate.py build-eval-set --from-report results/evaluation_20260228_170735.json   # once
python src/evaluate.py build-eval-set --n-synthetic 50 --output data/eval_sets/local_n50.json  # from the config's DATA_PATH notes
python src/evaluate.py run --model <ollama tag> --host http://127.0.0.1:11434 [--eval-set <file>] [--limit 5]
```

The reports contain real clinical notes: keep them on the secured server.

### Output check: `scripts/audit_output.py`

```bash
python scripts/audit_output.py <file.csv> [<file.csv> ...]
```

For every `*_deidentified` column it counts the cells that still contain:
- a phone number, an email, a URL, or a valid Israeli ID;
- an age phrase;
- a full date (d/m/y or ISO);
- a doctor title followed by a word that is not common in the file (the pipeline's own title pattern);
- error rows, or broken placeholders.

It prints counts only, so its output can be shared. Run it on every file before it is shared, and compare it with the `_deid_flags` column.

## Testing

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests
```

The tests use synthetic text only:
- `tests/test_privacy.py`: the always-on rules, every switch, the date rules, the outputs, the audit, the residual metric;
- `tests/test_pipeline.py`: input handling, row alignment, and stopping and continuing a run (checkpoint);
- `tests/test_evaluation.py`: the evaluation code.

## Privacy

Only process data you are authorized to use. Never commit input data, outputs, `.env`, or model paths; `.gitignore` excludes the usual output names. `_deidentified_final.csv`, `_extractions.jsonl` and `_extractions.partial.jsonl` must never leave the secured machine.
