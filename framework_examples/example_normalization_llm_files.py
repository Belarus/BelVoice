"""
Скрыпт для нармалізацыі ўсіх *.txt файлаў у дырэкторыі радок за радком у файлы *.txt.normalized.
"""

import argparse
from pathlib import Path

from belvoice.synth.normalization.NormalizationLLM import NormalizationLLM

import litellm
litellm._turn_on_debug()
litellm.use_litellm_proxy = True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize all *.txt files in a directory line by line into *.txt.normalized files."
    )
    parser.add_argument("directory", type=Path, help="Directory with *.txt files")
    parser.add_argument(
        "--model",
        default="gemini/gemma-4-31b-it",
        help="LLM model name (default: %(default)s)",
    )
    args = parser.parse_args()

    normalizer = NormalizationLLM(args.model, reasoning_effort="low")

    for path in sorted(args.directory.glob("*.txt")):
        out_path = path.with_name(path.name + ".normalized")
        if out_path.exists():
            print("Нармалізаваны файл ужо існуе: %s" % out_path)
            continue
        print("Нармалізацыя %s -> %s" % (path, out_path))
        result_lines = []
        with path.open("r", encoding="utf-8") as src:
            for line in src:
                text = line.strip()
                if not text:
                    result_lines.append("")
                    continue
                text = normalizer.normalize(text, force_normalization=True)
                result_lines.append(text)
        with out_path.open("w", encoding="utf-8") as dst:
            dst.write("\n".join(result_lines) + "\n")


if __name__ == "__main__":
    main()
