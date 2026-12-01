import pytest
from belvoice.synth.phonemization.PhonemizationBelG2P import PhonemizationBelG2P


def test_convert_returns_ipa2tts():
    phonemizer = PhonemizationBelG2P()
    result = phonemizer.convert("ё́н адказа́ў")

    assert result == "ˈjɔn̪ at̪kaˈz̪aw"


def test_convert_empty_string():
    phonemizer = PhonemizationBelG2P()
    result = phonemizer.convert("")

    assert result == ""


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
