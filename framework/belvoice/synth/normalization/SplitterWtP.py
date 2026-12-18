"""
Клас для разбору тэксту на асобныя сказы з выкарыстаннем мадэлі wtpsplit (SaT).

Яна гэта робіць з высокай дакладнасцю, нават калі ў сказах ёсць скароты, шматразовыя
знакі прыпынку і г.д.
"""
import re

from wtpsplit import SaT


class SpliterWtP:
    def __init__(self, model_name: str = "sat-3l-sm"):
        # 1. Загружаем мадэль (пры першым запуску яна спампуецца з Hugging Face)
        self.sat = SaT(model_name, ort_providers=["CPUExecutionProvider"])
        # альтэрнатыва - праз GPU: ort_providers=["CUDAExecutionProvider"],  sat.half().to("cuda"), глядзі https://github.com/segment-any-text/wtpsplit

    def split(self, paragraphs: list[str], threshold: float = 0.45) -> list[list[str]]:
        """
        Разбівае абзац на сказы.
        threshold=0.45 — крыху больш кансерватыўны парог (замест стандартных 0.25),
        каб радзей разбіваць сказы на скаротах і шматразовых знаках прыпынку.
        """
        # Нармалізуем лішнія пераносы радкоў і прабелы, калі тэкст узяты з HTML
        clean_paragraphs = [re.sub(r"\s+", " ", p).strip() for p in paragraphs]
        if not any(clean_paragraphs):
            return []

        raw_results = self.sat.split(clean_paragraphs, threshold=threshold)

        # wtpsplit пакідае прабелы ў канцы сказаў, таму робім .strip()
        result = []
        for raw_sentences in raw_results:
            sentences = []
            for sent in raw_sentences:
                sent = sent.strip()
                # Страхоўка: калі раптам асобна адкалоўся фрагмент толькі са знакаў
                # прыпынку (напр. ад "??!")
                if sentences and re.fullmatch(r"[.!?,;:…\"'»«()\-—]+", sent):
                    sentences[-1] += sent
                else:
                    sentences.append(sent)
            result.append(sentences)

        return result
