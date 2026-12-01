#
# Гэты клас стварае stresses-stat.dawg2 з amohrafy_naciski_stat.txt.
#

import dawg
from pathlib import Path

HALOSNYJA = "ёуеыаоэяіюЁУЕЫАОЭЯІЮ"


def convert_txt_to_dawg(
        txt_path: str | Path,
        dawg_path: str | Path
) -> None:
    # 1. Чытаем тэкставы файл (абавязкова ў UTF-8) і рыхтуем пары (ключ, індэкс націскной галоснай)
    items: list[tuple[str, int]] = []
    seen: set[str] = set()
    with open(txt_path, "r", encoding="utf-8") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            if line.count("+") != 1:
                raise ValueError(f"Няправільны фармат радка {line_num}: {line!r}")
            plus_pos = line.index("+")
            word = line.replace("+", "")
            if not word or "\x00" in word:
                raise ValueError(f"Няправільны ключ у радку {line_num}: {word!r}")
            if word in seen:
                raise ValueError(f"Дублікат слова ў радку {line_num}: {line!r}")
            seen.add(word)
            if plus_pos == 0 or line[plus_pos - 1] not in HALOSNYJA:
                raise ValueError(f"Націск павінен стаяць пасля галоснай у радку {line_num}: {line!r}")
            value = sum(1 for c in line[:plus_pos] if c in HALOSNYJA) - 1
            items.append((word, value))

    # 2. Будуем DAWG
    trie = dawg.IntDAWG(items)

    # 3. Захоўваем у бінарны файл
    trie.save(str(dawg_path))
    print(f"Гатова! Захавана {len(items)} запісаў у {dawg_path}")


if __name__ == "__main__":
    convert_txt_to_dawg("amohrafy_naciski_stat.txt",
                        "../../framework/belvoice/synth/stress/stresses-stat.dawg2")
