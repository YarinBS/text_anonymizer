"""
main.py

Entry point of the de-identification pipeline. It:
1. extracts the PII of each note of every configured column with the model (or reuses saved
   extractions; with RETRY_FAILED the failed rows among them go to the model again),
2. counts words over the whole input for the doctor-title rule (redaction.build_name_stats, in memory),
   then replaces the PII (utils.deidentify_text), keeping the input row order,
3. writes <input>_deidentified_final.csv, and optionally the extractions (SAVE_EXTRACTIONS) and an
   allowlisted <input>_shareable.csv (SHARE_COLUMNS).
With Ollama, step 1 saves each answer to <input>_extractions.partial.jsonl as it arrives; a stopped run
continues from it when started again, and the file is deleted once step 3 is done. A STOP.txt next to
the input's folder stops the run cleanly (see README, "Stop and continue").

Helpers live in utils.py; this file holds only the pipeline flow. See README.md for the switches.

Usage: python src/main.py   (settings: config/config.yaml and the hospital file it names in HOSPITAL_CONFIG)
"""

import json
from pathlib import Path

from config import config, load_config
from logger import get_logger
from redaction import build_name_stats
from utils import (checkpoint_meta,
                   date_column,
                   deidentify_text,
                   extract_pii_from_text,
                   get_system_prompt,
                   split_text_cells,
                   load_extractions,
                   load_input,
                   load_model,
                   open_checkpoint,
                   reused_extraction,
                   StopRequested,
                   save_extractions,
                   text_hash,
                   unload_model,
                   validate_config,
                   write_shareable)


logger = get_logger()


def main():
    load_config()
    validate_config(config)
    data_path = Path(config["DATA_PATH"])
    df = load_input(data_path, config["COLUMNS_TO_DEIDENTIFY"])
    validate_config(config, df)

    reuse_path = config.get("REUSE_EXTRACTIONS")
    reused = load_extractions(Path(reuse_path)) if reuse_path else None
    retry_failed = reused is not None and config.get("RETRY_FAILED", False)
    extractions_path = data_path.with_name(f"{data_path.stem}_extractions.jsonl")
    if retry_failed and config.get("SAVE_EXTRACTIONS", False) and extractions_path.resolve() == Path(reuse_path).resolve():
        raise ValueError(f"RETRY_FAILED would overwrite the reused extractions {reuse_path}; "
                         "run on an input in another folder (its extractions are written next to it)")
    # Another Windows user stops an Ollama run by creating STOP.txt next to the notes folder (she need not
    # know which folder the run reads). The run never deletes it, so a left-over file must stop a new run
    # here, with a clear message, rather than silently at its first note.
    stop_file = data_path.resolve().parent.parent / "STOP.txt"
    use_checkpoint = reused is None and config.get("BACKEND", "vllm") == "ollama"
    if use_checkpoint and stop_file.exists():
        raise RuntimeError(f"Delete {stop_file} to start the run")

    model = None
    if reused is not None:
        # Said at the start, so a REUSE_EXTRACTIONS left set from an earlier run is noticed before the run ends.
        logger.info(f"Reusing extractions from {reuse_path}"
                    + ("; failed rows go to the model again (RETRY_FAILED)" if retry_failed else "; model not loaded"))
    else:
        model = load_model(model_path=config["MODEL_PATH"])
        logger.info("Model loaded successfully")
    system_prompt = get_system_prompt()

    # Ollama runs can take days on the hospital GPU: every answer is saved as it arrives, and a new run
    # with the same input continues from there. vLLM answers in one batch, so it has nothing to resume.
    checkpoint, checkpointed = None, {}
    checkpoint_path = data_path.with_name(f"{data_path.stem}_extractions.partial.jsonl")
    if use_checkpoint:
        checkpoint, checkpointed = open_checkpoint(checkpoint_path, checkpoint_meta(config, system_prompt))
        logger.info(f"Checkpoint (internal, contains PII): {checkpoint_path}"
                    + (f"; resuming, {len(checkpointed)} notes already done" if checkpointed else ""))

    visit_dates = date_column(df, config.get("VISIT_DATE_COLUMN"), config.get("VISIT_DATE_FORMAT"))
    birthdates = date_column(df, config.get("BIRTHDATE_COLUMN"), config.get("BIRTHDATE_FORMAT"))
    saved_extractions = []
    retried_any = False

    # 1. Extract (or reuse) every column first: the doctor-title rule needs counts over the whole file.
    columns, short_cells = {}, {}
    for column_name in config["COLUMNS_TO_DEIDENTIFY"]:
        logger.info(f"Processing column: {column_name}")
        records, rules_only, short_cells[column_name] = split_text_cells(df, column_name)
        indices = [index for index, _ in records]
        data = [text for _, text in records]

        if reused is not None:
            # A row without a saved extraction is treated as failed, never as "no PII".
            extracted_piis = [reused_extraction(reused, column_name, i, text) for i, text in zip(indices, data)]
            retry = [k for k, pii in enumerate(extracted_piis) if "raw_response" in pii] if retry_failed else []
            if retry:
                logger.info(f"Sending {len(retry)} failed rows of {column_name!r} to the model again")
                if model is None:
                    model = load_model(model_path=config["MODEL_PATH"])
                new = extract_pii_from_text(texts=[data[k] for k in retry], model=model, system_prompt=system_prompt)
                if len(new) != len(retry):
                    raise RuntimeError(f"Model returned {len(new)} results for {len(retry)} retried texts in column {column_name!r}")
                for k, pii in zip(retry, new):
                    extracted_piis[k] = pii
                retried_any = True
        elif checkpoint is not None:
            # Notes saved by an interrupted run are reused when their text is unchanged (same hash check
            # as REUSE_EXTRACTIONS); all others go to the model.
            extracted_piis = [reused_extraction(checkpointed, column_name, i, text) for i, text in zip(indices, data)]
            todo = [k for k, pii in enumerate(extracted_piis) if "raw_response" in pii]
            logger.info(f"Extracting PII from text: {len(todo)} of {len(data)} notes to do")

            def save(position, pii):
                k = todo[position]
                if "raw_response" not in pii:  # failed notes are not saved, so a resume sends them again
                    checkpoint.write(json.dumps({"column": column_name, "row": indices[k], "text_sha256": text_hash(data[k]),
                                                 "extraction": pii}, ensure_ascii=False, default=str) + "\n")
                    checkpoint.flush()

            try:
                new = extract_pii_from_text(texts=[data[k] for k in todo], model=model, system_prompt=system_prompt,
                                            on_result=save, stop_file=stop_file)
            except StopRequested:
                # Clean stop: answers so far are in the checkpoint; no final file is written, because the
                # doctor-title counts need the whole input.
                checkpoint.close()
                saved = sum(1 for _ in checkpoint_path.open(encoding="utf-8")) - 1  # minus the meta line
                unload_model(model, config)
                logger.info(f"{stop_file} found: stopped; {saved} notes saved in {checkpoint_path}. "
                            f"Delete {stop_file.name} and run again to continue.")
                return
            if len(new) != len(todo):
                raise RuntimeError(f"Model returned {len(new)} results for {len(todo)} texts in column {column_name!r}")
            for k, pii in zip(todo, new):
                extracted_piis[k] = pii
        else:
            logger.info("Extracting PII from text...")
            extracted_piis = extract_pii_from_text(
                texts=data,
                model=model,
                system_prompt=system_prompt
            )

        if len(data) != len(extracted_piis):
            raise RuntimeError(
                f"Model returned {len(extracted_piis)} results for {len(data)} "
                f"input texts in column {column_name!r}"
            )

        # Number-only cells kept from the model still pass the fixed rules: an empty extraction makes
        # deidentify_text apply only the date rules and the regex backstop.
        indices += [index for index, _ in rules_only]
        data += [text for _, text in rules_only]
        extracted_piis += [{} for _ in rules_only]

        failed = [index for index, pii in zip(indices, extracted_piis) if "raw_response" in pii]
        if failed:
            # Row indices only: the texts and the raw answers contain PII.
            logger.warning(f"{len(failed)} rows in {column_name!r} failed and were replaced by [ANONYMIZATION_ERROR]: rows {failed}")
        columns[column_name] = (indices, data, extracted_piis)

    # 2. Counts over the whole input (in memory only; the doctor lexicon holds names).
    name_stats = None
    if config.get("REGEX_BACKSTOP", False):
        name_stats = build_name_stats((text for _, data, _ in columns.values() for text in data),
                                      (pii for _, _, piis in columns.values() for pii in piis))

    # 3. Replace.
    for column_name, (indices, data, extracted_piis) in columns.items():
        logger.info(f"Removing PII from text in column: {column_name}")
        # vLLM preserves batch order; the length check above makes positional pairing safe.
        results = [
            deidentify_text(text, extracted_pii,
                            visit_date=None if visit_dates is None else visit_dates.loc[index],
                            birthdate=None if birthdates is None else birthdates.loc[index],
                            name_stats=name_stats)
            for index, text, extracted_pii in zip(indices, data, extracted_piis)
        ]

        deidentified_column = f"{column_name}_deidentified"
        df[deidentified_column] = ""
        df.loc[indices, deidentified_column] = [text for text, _ in results]
        # A cell of at most 1 character is not sent to the model (it cannot identify anyone): kept as it is.
        short = short_cells[column_name]
        df.loc[short, deidentified_column] = df.loc[short, column_name]
        if config.get("FLAGS_COLUMN", False):
            df[f"{column_name}_deid_flags"] = ""
            df.loc[indices, f"{column_name}_deid_flags"] = [";".join(flags) for _, flags in results]
        saved_extractions += [{"column": column_name, "row": index, "text_sha256": text_hash(text), "extraction": pii}
                              for index, text, pii in zip(indices, data, extracted_piis)]

    output_path = data_path.with_name(f"{data_path.stem}_deidentified_final.csv")
    df.to_csv(output_path, index=False, encoding="utf-8")

    if config.get("SAVE_EXTRACTIONS", False) and (reused is None or retried_any):
        save_extractions(extractions_path, saved_extractions)
        logger.info(f"Raw extractions (internal, contains PII): {extractions_path}")

    write_shareable(df, data_path.with_name(f"{data_path.stem}_shareable.csv"), config)
    if checkpoint is not None:
        # Only after every output is written; it holds PII and is a copy of the final extractions.
        checkpoint.close()
        checkpoint_path.unlink()
    logger.info("Done!")


if __name__ == "__main__":
    main()
