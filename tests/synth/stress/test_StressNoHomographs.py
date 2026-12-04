import pytest
from belvoice.synth.stress.StressNoHomographs import StressNoHomographs


@pytest.mark.parametrize(
    "text, expected_text",
    [
        ("", ""),
        ("не як ён", "не як ё́н"),
        ("не каб ён", "не каб ё́н"),
        ("не так бачны", "не так ба́чны"),
        ("не ён", "не ё́н"),
        ("не я", "не я́"),
    ],
)
def test_unstressed_function_words(text: str, expected_text: str):
    stresser = StressNoHomographs()
    assert stresser.apply_stresses(text) == expected_text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
