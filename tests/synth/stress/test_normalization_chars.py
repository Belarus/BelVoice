from belvoice.synth.normalization.NormalizationLLM import NormalizationLLM


if __name__ == "__main__":
    test_sentences = [
        # Чыстыя сказы (павінны вяртаць False)
        ("Сёння выдатнае надвор’е: мы (я і ты) пойдзем у па́рк!", False),
        ("Гэ́та кампʼю́тар, а вось — п’е́са пра в’етна́мцаў…", False),
        ("Ён сказа́ў: «Прывіта́нне, до́м мо́й!» — і за́раз жа сышо́ў.", False),
        ("Адзі́н, два́, тры́ — [па́ўза] — пачалі́!", False),
        # Патрабуюць нармалізацыі (павінны вяртаць True)
        ("У 2027 го́дзе ўсё́ будзе іна́кш.", True),        # лічбы
        ("Зні́жка 50% на ўсе тава́ры!", True),            # лічбы і %
        ("Ко́шт / су́ма: № пяць.", True),                 # спецсімвалы / і №
        ("Мы наве́далі БДУ́ і АА́Н.", True),               # абрэвіятура нават з націскам
        ("А́драс — ву́л. Яку́ба Ко́ласа.", True),           # скарот з націскамі
        ("Гэ́та аб’я́ва БелТА́.", True),                   # CamelCase з апострафам і націскам
    ]

    norm = NormalizationLLM("test")
    for sentence, expected in test_sentences:
        result = norm.needs_text_normalization(sentence)
        status = "OK" if result == expected else "ПАМЫЛКА"
        print(f"[{status}] ({result}) -> {sentence}")
