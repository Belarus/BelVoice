import pytest
from belvoice.synth.phonemization.PhonemizationBelG2P import PhonemizationBelG2P


@pytest.mark.parametrize(
    "text, expected_ipa",
    [
        ("", ""),
        ("ё́н адказа́ў", "ˈjɔn̪ at̪kaˈz̪aw"),
        ("не ё́н", "nʲa ˈjɔn̪"),
        ("не я́", "nʲa ˈja"),
    ],
)
def test_convert_returns_ipa2tts(text: str, expected_ipa: str):
    phonemizer = PhonemizationBelG2P()
    assert phonemizer.convert(text) == expected_ipa


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
