import pytest
from belvoice.synth.stress.StressLLM import StressLLM
from pathlib import Path
from unittest.mock import patch

DICTIONARY_FILE = Path(__file__).parent / "test_upper_lower.md"


def _make_llm() -> StressLLM:
    return StressLLM(model_name="dummy", requests_file=DICTIONARY_FILE)


def test_upper_case_no_llm():
    llm = _make_llm()
    with patch.object(StressLLM, "_request_llm") as mocked_request_llm:
        result = llm.apply_stresses("Без Яны.")

    mocked_request_llm.assert_not_called()
    assert result == "Без Я́ны."


def test_lower_case_no_llm():
    llm = _make_llm()
    with patch.object(StressLLM, "_request_llm") as mocked_request_llm:
        result = llm.apply_stresses("Пайшлі яны самі.")

    mocked_request_llm.assert_not_called()
    assert result == "Пайшлі яны́ самі."


def test_upper_case_calls_llm():
    llm = _make_llm()
    with patch.object(StressLLM, "_request_llm", return_value="Я́на") as mocked_request_llm:
        result = llm.apply_stresses("Прыйшла Яна.")

    mocked_request_llm.assert_called_once()
    assert result == "Прыйшла Я́на."


def test_lower_case_calls_llm():
    llm = _make_llm()
    with patch.object(StressLLM, "_request_llm", return_value="яна́") as mocked_request_llm:
        result = llm.apply_stresses("Прыйшла яна.")

    mocked_request_llm.assert_called_once()
    assert result == "Прыйшла яна́."


def test_callback_progress():
    llm = StressLLM(model_name="dummy", requests_file=DICTIONARY_FILE)
    with patch.object(StressLLM, "_request_llm", return_value="Я́на"):
        result = llm.apply_stresses("Без Яны. Прыйшла Яна.")

    assert result == "Без Я́ны. Прыйшла Я́на."


def test_callback_empty_text():
    llm = StressLLM(model_name="dummy", requests_file=DICTIONARY_FILE)
    result = llm.apply_stresses("")

    assert result == ""


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
