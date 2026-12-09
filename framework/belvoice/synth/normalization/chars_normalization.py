# Нармалізуе знакі пунктуацыі ў тэксце, каб засталіся толькі вядомыя токены.

import re

def normalize_chars(text: str) -> str:
    normalized_text = text.replace("\u00b4", "\u0301") # націск
    normalized_text = re.sub(r"(?<=[\u0400-\u04FF])[\u0027\u2019](?=[\u0400-\u04FF])", "\u02bc", normalized_text) # злучок
    normalized_text = normalized_text.replace("–", "—")
    normalized_text = normalized_text.replace("…", "...")
    normalized_text = normalized_text.replace("[", "(")
    normalized_text = normalized_text.replace("]", ")")
    normalized_text = re.sub(r"[<>\-№/\*_□]", " ", normalized_text)
    return normalized_text
