#
# Чытае граматычную базу і робіць другі крок для стварэння stresses-nohomographs.dawg2 з спісам націскаў, для якіх няма аманіміі.
#
# Гэты клас стварае stresses-nohomographs.dawg2 з stresses-nohomographs.tsv.
#
import dawg
from pathlib import Path


def convert_tsv_to_dawg(
        tsv_path: str | Path,
        dawg_path: str | Path
) -> None:
    # 1. Чытаем TSV (абавязкова ў UTF-8) і рыхтуем пары (ключ, значэнне)
    items: list[tuple[str, int]] = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                raise ValueError(f"Няправільны фармат радка {line_num}: {line!r}")
            word, raw_value = parts
            if not word or "\x00" in word:
                raise ValueError(f"Няправільны ключ у радку {line_num}: {word!r}")
            try:
                value = int(raw_value)
            except ValueError as e:
                raise ValueError(f"Значэнне для {word!r} павінна быць int, атрымана: {raw_value!r}") from e
            items.append((word, value))

    # 2. Будуем DAWG
    trie = dawg.IntDAWG(items)

    # 3. Захоўваем у бінарны файл
    trie.save(str(dawg_path))
    print(f"Гатова! Захавана {len(items)} запісаў у {dawg_path}")


if __name__ == "__main__":
    convert_tsv_to_dawg("stresses-nohomographs.tsv",
                        "../../framework/belvoice/synth/stress/stresses-nohomographs.dawg2")
