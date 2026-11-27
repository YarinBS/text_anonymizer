import importlib
import sys

import pandas as pd
import pytest


sys.path.insert(0, "src")


def load_utils(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "/tmp/test-model")
    return importlib.import_module("utils")


def test_valid_text_records_preserve_original_indices(monkeypatch):
    utils = load_utils(monkeypatch)
    frame = pd.DataFrame({"text": ["first", 123, None, "second"]})

    assert utils.get_valid_text_records(frame, "text") == [
        (0, "first"),
        (3, "second"),
    ]


def test_main_fails_before_writing_when_model_result_count_differs(monkeypatch, tmp_path):
    main = importlib.import_module("main")
    monkeypatch.setattr(main, "load_config", lambda: None)
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "input_deidentified_final.csv"
    pd.DataFrame({"text": ["first", "second", "third"]}).to_csv(input_path, index=False)

    monkeypatch.setattr(main, "config", {
        "DATA_PATH": str(input_path),
        "COLUMNS_TO_DEIDENTIFY": ["text"],
        "MODEL_PATH": "/tmp/test-model",
        "BACKEND": "vllm",
        "VLLM_CONFIG": {},
    })
    monkeypatch.setattr(main, "load_model", lambda model_path: object())
    monkeypatch.setattr(main, "get_system_prompt", lambda: "prompt")
    monkeypatch.setattr(main, "extract_pii_from_text", lambda **kwargs: [{}, {}])

    with pytest.raises(RuntimeError, match="returned 2 results for 3"):
        main.main()

    assert not output_path.exists()


def test_main_preserves_multiline_fields_and_original_columns(monkeypatch, tmp_path):
    main = importlib.import_module("main")
    monkeypatch.setattr(main, "load_config", lambda: None)
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "input_deidentified_final.csv"
    pd.DataFrame({"id": [1], "text": ["first\nsecond"]}).to_csv(input_path, index=False)

    monkeypatch.setattr(main, "config", {
        "DATA_PATH": str(input_path),
        "COLUMNS_TO_DEIDENTIFY": ["text"],
        "MODEL_PATH": "/tmp/test-model",
        "BACKEND": "vllm",
        "VLLM_CONFIG": {},
    })
    monkeypatch.setattr(main, "load_model", lambda model_path: object())
    monkeypatch.setattr(main, "get_system_prompt", lambda: "prompt")
    monkeypatch.setattr(main, "extract_pii_from_text", lambda **kwargs: [{}])
    monkeypatch.setattr(main, "deidentify_text", lambda text, extracted, **kwargs: (f"redacted: {text}", []))

    main.main()
    result = pd.read_csv(output_path)

    assert len(result) == 1
    assert result.loc[0, "text"] == "first\nsecond"
    assert result.loc[0, "text_deidentified"] == "redacted: first\nsecond"
    assert result.loc[0, "id"] == 1


def test_main_converts_txt_input_to_csv(monkeypatch, tmp_path):
    main = importlib.import_module("main")
    monkeypatch.setattr(main, "load_config", lambda: None)
    input_path = tmp_path / "input.txt"
    output_path = tmp_path / "input_deidentified_final.csv"
    input_path.write_text("first note\nsecond note\n", encoding="utf-8")

    monkeypatch.setattr(main, "config", {
        "DATA_PATH": str(input_path),
        "COLUMNS_TO_DEIDENTIFY": ["note"],
        "MODEL_PATH": "/tmp/test-model",
        "BACKEND": "vllm",
        "VLLM_CONFIG": {},
    })
    monkeypatch.setattr(main, "load_model", lambda model_path: object())
    monkeypatch.setattr(main, "get_system_prompt", lambda: "prompt")
    monkeypatch.setattr(main, "extract_pii_from_text", lambda **kwargs: [{}, {}])
    monkeypatch.setattr(main, "deidentify_text", lambda text, extracted, **kwargs: (f"redacted: {text}", []))

    main.main()
    result = pd.read_csv(output_path)

    assert list(result.columns) == ["note", "note_deidentified"]
    assert result["note"].tolist() == ["first note", "second note"]


def test_txt_input_rejects_multiple_configured_columns(monkeypatch, tmp_path):
    main = importlib.import_module("main")
    monkeypatch.setattr(main, "load_config", lambda: None)
    input_path = tmp_path / "input.txt"
    input_path.write_text("note", encoding="utf-8")

    monkeypatch.setattr(main, "config", {
        "DATA_PATH": str(input_path),
        "COLUMNS_TO_DEIDENTIFY": ["first", "second"],
        "MODEL_PATH": "/tmp/test-model",
        "BACKEND": "vllm",
        "VLLM_CONFIG": {},
    })

    with pytest.raises(ValueError, match="exactly one configured column"):
        main.main()


def write_configs(folder, shared: str, hospitals: dict):
    """A config folder of its own: config.yaml plus one <name>.yaml per hospital."""
    (folder / "config.yaml").write_text(shared, encoding="utf-8")
    for name, text in hospitals.items():
        (folder / f"{name}.yaml").write_text(text, encoding="utf-8")


@pytest.fixture
def config_module(monkeypatch, tmp_path):
    """config.py reading from tmp_path, with its own `config` dict so no test leaks settings into another."""
    module = importlib.import_module("config")
    monkeypatch.setattr(module, "CONFIG_DIR", tmp_path)
    monkeypatch.setattr(module, "config", {})
    return module


def test_hospital_config_is_added_to_the_shared_one(monkeypatch, tmp_path, config_module):
    monkeypatch.setenv("MODEL_PATH", "/tmp/test-model")
    write_configs(tmp_path, "HOSPITAL_CONFIG: a\nMODEL_PATH: ${MODEL_PATH}\n",
                  {"a": "DATA_PATH: data/notes.csv\nREGEX_BACKSTOP: true\n", "b": "REGEX_BACKSTOP: false\n"})

    import os
    original_directory = os.getcwd()
    try:
        os.chdir(tmp_path)  # relative paths start at the repo root, not at the working directory
        loaded = config_module.load_config()
    finally:
        os.chdir(original_directory)

    assert loaded is config_module.config  # filled in place: other modules hold this dict
    assert loaded == {"HOSPITAL_CONFIG": "a", "MODEL_PATH": "/tmp/test-model", "REGEX_BACKSTOP": True,
                      "DATA_PATH": str(config_module.PROJECT_ROOT / "data" / "notes.csv")}


def test_key_in_both_files_stops_the_run(tmp_path, config_module):
    # Otherwise a switch turned on in config.yaml would be silently undone by the hospital file.
    write_configs(tmp_path, "HOSPITAL_CONFIG: a\nREGEX_BACKSTOP: true\n", {"a": "REGEX_BACKSTOP: false\n"})
    with pytest.raises(ValueError, match="REGEX_BACKSTOP"):
        config_module.load_config()


def test_unknown_or_missing_hospital_stops_the_run(tmp_path, config_module):
    write_configs(tmp_path, "HOSPITAL_CONFIG: absent\n", {"a": "DATA_PATH: x.csv\n"})
    with pytest.raises(FileNotFoundError, match="available: \\['a'\\]"):
        config_module.load_config()
    write_configs(tmp_path, "MODEL_PATH: x\n", {})
    with pytest.raises(ValueError, match="HOSPITAL_CONFIG"):
        config_module.load_config()


# --- Checkpoint and resume (Ollama path) -------------------------------------------------------------

NOTES = ["alpha", "bravo", "charlie", "delta", "echo"]


def run_ollama_main(monkeypatch, folder, fail=(), stop_at=None, model_tag="m", stop_file_after=None, unloads=None):
    """
    Run main on NOTES with a fake Ollama extraction; return the texts sent to the model.

    `stop_at=n` raises KeyboardInterrupt when the n-th note of this run is sent (a Ctrl+C mid-run);
    notes in `fail` come back as failed answers; `stop_file_after=n` creates STOP.txt after n notes, and
    the fake then behaves like _extract_pii_ollama (no more notes sent, StopRequested).
    """
    main = importlib.import_module("main")
    input_path = folder / "input.csv"
    if not input_path.exists():
        pd.DataFrame({"text": NOTES}).to_csv(input_path, index=False)
    monkeypatch.setattr(main, "load_config", lambda: None)
    monkeypatch.setattr(main, "config", {
        "DATA_PATH": str(input_path),
        "COLUMNS_TO_DEIDENTIFY": ["text"],
        "MODEL_PATH": None,  # config.py always sets it; Ollama does not use it
        "BACKEND": "ollama",
        "OLLAMA_CONFIG": {"MODEL": model_tag, "OPTIONS": {"num_ctx": 8192}},
        "SAVE_EXTRACTIONS": True,
    })
    monkeypatch.setattr(main, "load_model", lambda model_path: object())
    monkeypatch.setattr(main, "get_system_prompt", lambda: "prompt")
    monkeypatch.setattr(main, "deidentify_text",
                        lambda text, extracted, **kwargs: (f"{text}:{extracted.get('tag', 'ERROR')}", []))
    monkeypatch.setattr(main, "unload_model", lambda client, cfg: (unloads if unloads is not None else []).append(1))
    sent = []

    def fake_extract(texts, model, system_prompt, on_result=None, stop_file=None):
        results = []
        for position, text in enumerate(texts):
            if stop_file is not None and stop_file.exists():
                raise main.StopRequested
            sent.append(text)
            if stop_at is not None and len(sent) == stop_at:
                raise KeyboardInterrupt
            result = {"raw_response": "bad"} if text in fail else {"tag": text.upper()}
            on_result(position, result)
            results.append(result)
            if stop_file_after is not None and len(sent) == stop_file_after:
                stop_file.write_text("", encoding="utf-8")  # the colleague creates the file
        return results

    monkeypatch.setattr(main, "extract_pii_from_text", fake_extract)
    main.main()
    return sent


def checkpoint_lines(folder):
    return (folder / "input_extractions.partial.jsonl").read_text(encoding="utf-8").splitlines()


def test_interrupted_run_resumes_and_matches_a_full_run(monkeypatch, tmp_path):
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    full.mkdir(), resumed.mkdir()
    assert run_ollama_main(monkeypatch, full) == NOTES

    with pytest.raises(KeyboardInterrupt):
        run_ollama_main(monkeypatch, resumed, stop_at=3)
    assert len(checkpoint_lines(resumed)) == 1 + 2  # meta + the two finished notes
    assert not (resumed / "input_deidentified_final.csv").exists()

    assert run_ollama_main(monkeypatch, resumed) == NOTES[2:]  # only the unfinished notes
    for name in ["input_deidentified_final.csv", "input_extractions.jsonl"]:
        assert (full / name).read_text(encoding="utf-8") == (resumed / name).read_text(encoding="utf-8")
    assert not (resumed / "input_extractions.partial.jsonl").exists()  # PII copy removed at the end


def test_failed_note_is_not_checkpointed_and_runs_again(monkeypatch, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run_ollama_main(monkeypatch, tmp_path, fail={"bravo"}, stop_at=3)
    assert len(checkpoint_lines(tmp_path)) == 1 + 1  # alpha only; failed bravo is not saved
    assert run_ollama_main(monkeypatch, tmp_path) == NOTES[1:]


def test_cut_last_line_is_skipped(monkeypatch, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run_ollama_main(monkeypatch, tmp_path, stop_at=3)
    path = tmp_path / "input_extractions.partial.jsonl"
    path.write_text(path.read_text(encoding="utf-8")[:-10], encoding="utf-8")  # a hard stop mid-write

    assert run_ollama_main(monkeypatch, tmp_path) == NOTES[1:]
    result = pd.read_csv(tmp_path / "input_deidentified_final.csv")
    assert list(result["text_deidentified"]) == [f"{n}:{n.upper()}" for n in NOTES]


def test_checkpoint_from_another_model_stops_the_run(monkeypatch, tmp_path):
    with pytest.raises(KeyboardInterrupt):
        run_ollama_main(monkeypatch, tmp_path, stop_at=3)
    with pytest.raises(ValueError, match="another model"):
        run_ollama_main(monkeypatch, tmp_path, model_tag="other")


def test_ollama_reports_each_note_by_its_position(monkeypatch):
    # on_result must name the position in `texts`: the caller maps it back to the row it saves.
    utils = load_utils(monkeypatch)
    import ollama

    class FailingClient:
        def chat(self, **kwargs):
            raise ollama.ResponseError("down")

    monkeypatch.setitem(utils.config, "OLLAMA_CONFIG", {"MODEL": "m", "NUM_PARALLEL": 3})
    seen = []
    results = utils._extract_pii_ollama(["a", "b", "c", "d"], FailingClient(), "prompt",
                                        on_result=lambda position, pii: seen.append(position))
    assert sorted(seen) == [0, 1, 2, 3]
    assert len(results) == 4


def test_stop_file_stops_saves_and_unloads(monkeypatch, tmp_path):
    texts = tmp_path / "texts"
    texts.mkdir()
    unloads = []
    assert run_ollama_main(monkeypatch, texts, stop_file_after=2, unloads=unloads) == NOTES[:2]

    assert len(checkpoint_lines(texts)) == 1 + 2  # both answers saved
    assert not (texts / "input_deidentified_final.csv").exists()  # no half output
    assert unloads == [1]
    assert (tmp_path / "STOP.txt").exists()  # next to the notes folder, never deleted by the run


def test_left_over_stop_file_blocks_start_then_resume_matches_full_run(monkeypatch, tmp_path):
    texts, full = tmp_path / "texts", tmp_path / "other" / "full"
    texts.mkdir(), full.mkdir(parents=True)
    run_ollama_main(monkeypatch, texts, stop_file_after=2)

    main = importlib.import_module("main")
    loaded = []
    with pytest.raises(RuntimeError, match="STOP.txt"):
        monkeypatch.setattr(main, "load_model", lambda model_path: loaded.append(1))
        main.main()
    assert loaded == []  # stopped before the model was loaded

    (tmp_path / "STOP.txt").unlink()
    assert run_ollama_main(monkeypatch, texts) == NOTES[2:]
    run_ollama_main(monkeypatch, full)
    assert (texts / "input_deidentified_final.csv").read_text(encoding="utf-8") == \
        (full / "input_deidentified_final.csv").read_text(encoding="utf-8")


def test_ollama_sends_no_note_after_the_stop_file_appears(monkeypatch, tmp_path):
    utils = load_utils(monkeypatch)
    import ollama
    stop_file = tmp_path / "STOP.txt"
    sent = []

    class Client:
        def chat(self, messages, **kwargs):
            sent.append(1)
            if len(sent) == 2:
                stop_file.write_text("", encoding="utf-8")
            raise ollama.ResponseError("fake")  # any answer will do; this one needs no JSON

    monkeypatch.setitem(utils.config, "OLLAMA_CONFIG", {"MODEL": "m", "NUM_PARALLEL": 1})
    with pytest.raises(utils.StopRequested):
        utils._extract_pii_ollama(["a", "b", "c", "d"], Client(), "prompt", stop_file=stop_file)
    assert len(sent) == 2


def test_failed_unload_is_logged_not_raised(monkeypatch):
    # Called after a clean stop: every answer is saved, so a dead server must not turn it into a crash.
    utils = load_utils(monkeypatch)
    calls = []

    class Client:
        def generate(self, **kwargs):
            calls.append(kwargs)
            raise ConnectionError("server down")

    utils.unload_model(Client(), {"OLLAMA_CONFIG": {"MODEL": "m"}})
    assert calls == [{"model": "m", "keep_alive": 0}]


# --- Speed: duplicates sent once, one-letter cells skipped ---------------------------------------------

def test_each_distinct_text_is_sent_once(monkeypatch):
    utils = load_utils(monkeypatch)
    sent = []

    def fake_backend(texts, model, system_prompt, on_result=None, stop_file=None):
        sent.extend(texts)
        answers = [{"tag": text} for text in texts]
        for position, pii in enumerate(answers):
            on_result(position, pii)
        return answers

    monkeypatch.setattr(utils, "_extract_unique", fake_backend)
    seen = []
    results = utils.extract_pii_from_text(["a", "b", "a"], None, "p", on_result=lambda p, pii: seen.append(p))

    assert sent == ["a", "b"]
    assert results == [{"tag": "a"}, {"tag": "b"}, {"tag": "a"}]
    assert results[0] is not results[2]  # own dict per row
    assert sorted(seen) == [0, 1, 2]  # every row still reaches the checkpoint


def test_duplicate_notes_through_main_checkpoint_one_line_per_row(monkeypatch, tmp_path):
    # Real dedupe wrapper, fake Ollama backend: the checkpoint and the output still cover every row.
    main = importlib.import_module("main")
    utils = importlib.import_module("utils")
    input_path = tmp_path / "input.csv"
    pd.DataFrame({"text": ["same note", "other note", "same note"]}).to_csv(input_path, index=False)
    sent = []

    def fake_backend(texts, model, system_prompt, on_result=None, stop_file=None):
        sent.extend(texts)
        answers = [{"tag": text.upper()} for text in texts]
        for position, pii in enumerate(answers):
            on_result(position, pii)
        return answers

    monkeypatch.setattr(utils, "_extract_unique", fake_backend)
    monkeypatch.setattr(main, "load_config", lambda: None)
    monkeypatch.setattr(main, "config", {
        "DATA_PATH": str(input_path), "COLUMNS_TO_DEIDENTIFY": ["text"], "MODEL_PATH": None,
        "BACKEND": "ollama", "OLLAMA_CONFIG": {"MODEL": "m", "OPTIONS": {}}, "SAVE_EXTRACTIONS": True,
    })
    monkeypatch.setattr(main, "load_model", lambda model_path: object())
    monkeypatch.setattr(main, "get_system_prompt", lambda: "prompt")
    monkeypatch.setattr(main, "deidentify_text", lambda text, extracted, **kwargs: (extracted["tag"], []))
    main.main()

    assert sent == ["same note", "other note"]
    result = pd.read_csv(tmp_path / "input_deidentified_final.csv")
    assert list(result["text_deidentified"]) == ["SAME NOTE", "OTHER NOTE", "SAME NOTE"]
    extractions = (tmp_path / "input_extractions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(extractions) == 3


def test_cells_are_routed_by_length_letters_and_digit_count(monkeypatch, tmp_path):
    main = importlib.import_module("main")
    input_path = tmp_path / "input.csv"
    cells = ["X", "  y ", "5", "ab", "052-123-4567", "123456789", "0.5", "6/9", "+972-52-1234567", "--"]
    pd.DataFrame({"text": cells}).to_csv(input_path, index=False)
    sent = []
    monkeypatch.setattr(main, "load_config", lambda: None)
    monkeypatch.setattr(main, "config", {
        "DATA_PATH": str(input_path), "COLUMNS_TO_DEIDENTIFY": ["text"], "MODEL_PATH": "/tmp/test-model",
        "BACKEND": "vllm", "VLLM_CONFIG": {},
    })
    monkeypatch.setattr(main, "load_model", lambda model_path: object())
    monkeypatch.setattr(main, "get_system_prompt", lambda: "prompt")
    monkeypatch.setattr(main, "extract_pii_from_text",
                        lambda texts, **kwargs: sent.extend(texts) or [{"from": "model"}] * len(texts))
    monkeypatch.setattr(main, "deidentify_text",
                        lambda text, extracted, **kwargs: (f"{'model' if extracted else 'rules'}: {text}", []))
    main.main()

    # A letter, or no letter with 7-10 digits (ID or phone) -> model.
    assert sent == ["ab", "052-123-4567", "123456789"]
    result = pd.read_csv(tmp_path / "input_deidentified_final.csv", keep_default_na=False, dtype=str)
    assert list(result["text_deidentified"]) == [
        "X", "  y ", "5",                                   # at most 1 character: copied
        "model: ab", "model: 052-123-4567", "model: 123456789",
        "rules: 0.5", "rules: 6/9", "rules: +972-52-1234567", "rules: --",  # other numbers: rules only
    ]


def test_rules_only_pass_removes_a_long_phone_number(monkeypatch):
    # A 12-digit +972 phone is not sent to the model; the regex backstop must still remove it.
    utils = load_utils(monkeypatch)
    monkeypatch.setitem(utils.config, "REGEX_BACKSTOP", True)
    text, flags = utils.deidentify_text("+972-52-1234567", {})
    assert "1234567" not in text
    assert any(flag.startswith("backstop:phone") for flag in flags)
