import importlib.resources
import dawg
import re
from .common import WORD_PATTERN, set_stress_from_start


class StressNoHomographs:
    """
    Пазначае націскі ў словах, якія адназначна вызначаныя ў Граматычнай базе.
    TODO: варта перарабіць на выкарыстанне marisa-trie ці LMDB
    """

    def __init__(self):
        dir = importlib.resources.files('belvoice.synth.stress')
        with importlib.resources.as_file(dir.joinpath('stresses-nohomographs.dawg2')) as dawg_path:
            self._stresses_nohomographs = dawg.IntDAWG().load(str(dawg_path))

    def apply_stresses(self, text: str) -> str:
        # Знаходзім усе беларускія словы ў тэксце
        matches = list(re.finditer(WORD_PATTERN, text, flags=re.IGNORECASE))

        result = ""
        last_end = 0
        for match in matches:
            word = match.group()
            # Дадаём у выніковы тэкст усё, што было паміж папярэднім і бягучым словам
            result += text[last_end:match.start()]
            last_end = match.end()

            if "\u0301" in word:
                # слова з ужо пазначаным націскам
                result += word
                continue

            word_lower = word.lower()

            if word in self._stresses_nohomographs:
                result += set_stress_from_start(word, self._stresses_nohomographs[word])
            elif word_lower in self._stresses_nohomographs:
                result += set_stress_from_start(word, self._stresses_nohomographs[word_lower])
            else:
                result += word

        # Дадаём хвост тэксту пасля апошняга знойдзенага слова
        result += text[last_end:]

        return result
