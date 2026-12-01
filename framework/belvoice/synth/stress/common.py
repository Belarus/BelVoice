WORD_PATTERN = r'[ёйцукенгшўзхфывапролджэячсмітьбю\-\u02BC\u0301]+'
STRESS_CHAR = "\u0301"
HALOSNYJA = "ёуеыаоэяіюЁУЕЫАОЭЯІЮ"


def set_stress_from_start(word: str, pos: int) -> str:
    if pos < 0:
        return word
    for i, c in enumerate(word):
        if c in HALOSNYJA:
            if pos == 0:
                return word[:i + 1] + STRESS_CHAR + word[i + 1:]
            pos -= 1
    return word


def word_match_case(original: str, result: str) -> str:
    """
    Калі зыходнае слова пачынаецца з вялікай літары, а вынік - з малой,
    робіць першую літару выніку вялікай (астатнія літары не мяняюцца).
    """
    if original[:1].isupper() and result[:1].islower():
        return result[0].upper() + result[1:]
    return result
