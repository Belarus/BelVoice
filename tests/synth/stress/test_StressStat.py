import pytest
from belvoice.synth.stress.StressStat import StressStat


@pytest.mark.parametrize(
    "text, expected_text",
    [
        ("", ""),
        ("не пад сілу", "не пад сі́лу")
    ],
)
def test_unstressed_function_words(text: str, expected_text: str):
    stresser = StressStat()
    assert stresser.apply_stresses(text) == expected_text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
