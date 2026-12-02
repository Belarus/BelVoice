# Архітэктура праекта BelVoice

**BelVoice** — модульны фрэймварк для апрацоўкі беларускага маўлення, які аб'ядноўвае пайплайны сінтэзу маўлення (**TTS**) і распазнавання маўлення (**ASR**) з улікам асаблівасцяў беларускай фанетыкі і марфалогіі (націскі, амографы, асіміляцыя, аканне/яканне, змякчэнне).

---

## 1. Архітэктурныя прынцыпы

1. **Модульнасць і кампазіцыя праз простыя інтэрфейсы**  
   Кожны этап апрацоўкі рэалізаваны як незалежны клас з простым API (падача радка або аб'екта `VoiceFile` -> вяртанне/мадыфікацыя выніку). Этапы можна камбінаваць у адвольным парадку, прапускаць або ўмешвацца ў прамежкавыя вынікі.
2. **Адсутнасць цяжкіх абавязковых залежнасцяў у ядры**  
   У `pyproject.toml` спіс `dependencies` пусты. Кожны модуль патрабуе толькі свае спецыфічныя бібліятэкі (`litellm`, `google-genai`, `torch`, `nemo_toolkit`, `omnilingual-asr`, `faster-whisper`, `pyannote.audio`, `silero-vad`, `jpype1`, `omnivoice`, `TTS`, `dawg`, `networkx`, `stanza` і г.д.), што дазваляе разгортваць лёгкія асяроддзі пад канкрэтны сцэнар (CPU, GPU або хмарныя API).
3. **Падзел на runtime-фрэймварк і афлайн-інструменты**  
   Пакет `belvoice` (`framework/belvoice/`) утрымлівае толькі код інферэнсу і апрацоўкі, а таксама кампактныя бінарныя/тэкставыя артэфакты (слоўнікі DAWG, вагі нейрасеткі, промпты, рэферэнснае аўдыя). Генерацыя слоўнікаў з `GrammarDB`, навучанне мадэлі націскаў і стварэнне TTS-корпусу вынесены ў `tools/`.
4. **Ідэмпатэнтнасць і паступовае ўдакладненне**  
   Модулі пазначэння націскаў прапускаюць словы, якія ўжо маюць знак націску (`U+0301`), а ASR-модулі прапускаюць ужо транскрыбаваныя сегменты `VoicePart`, што дазваляе будаваць каскады ад больш дакладных/дарагіх метадаў да хуткіх запасных і аднаўляць перарваную апрацоўку.

---

## 2. Структура рэпазіторыя

```text
BelVoice/
├── pyproject.toml                   # Канфігурацыя Python-пакета (setuptools, пакет з framework/)
├── README.md                        # Карыстальніцкая дакументацыя і спіс модуляў
├── STRESS.md                        # Падрабязнасці па пазначэнні націскаў у амографах
├── ARCHITECTURE.md                  # Гэты дакумент
│
├── framework/
│   └── belvoice/                    # Асноўны Python-пакет
│       ├── asr/                     # Падсістэма распазнавання маўлення (ASR)
│       │   ├── SplitData.py         # Агульная мадэль даных: VoiceFile, VoicePart + FFmpeg helper-ы
│       │   ├── split/               # VAD і дыярызацыя (SplitPyannote, SplitSileroVAD)
│       │   ├── merge/               # Аб'яднанне і пераразбіўка сегментаў (MergeWindow, MergeGraph, Merge2)
│       │   ├── stt/                 # Рухавікі Speech-to-Text (Nvidia, Facebook, Whisper, Gemini, GeminiLive)
│       │   └── itn/                 # Зваротная нармалізацыя (ITNParagraphs)
│       └── synth/                   # Падсістэма сінтэзу маўлення (TTS)
│           ├── normalization/       # Нармалізацыя і разбіўка сказаў (NormalizationSimple, NormalizationLLM, BelSplitter)
│           ├── stress/              # Каскад пазначэння націскаў + убудаваныя слоўнікі, промпты і вагі StressML
│           ├── phonemization/       # G2P-канвертацыя праз Java/BelG2P (PhonemizationBelG2P)
│           └── tts/                 # Рухавікі сінтэзу (TTSCoquiTTS, TTSOmniVoice + ref.wav)
│
├── framework_examples/              # Прыклады выкарыстання модуляў і тэставыя аўдыяфайлы
├── tests/                           # Модульныя тэсты (pytest)
└── tools/                           # Афлайн-інструменты падрыхтоўкі даных і навучання
    ├── export_grammardb/            # Java/Maven: экспарт з GrammarDB і Тлумачальнага слоўніка
    ├── export_grammardb2/           # Python: кампіляцыя TSV/TXT слоўнікаў націскаў у бінарныя .dawg2
    ├── stress_ml/                   # PyTorch: навучанне char-Transformer мадэлі StressML
    └── TTS-corpus/                  # Java/Maven: падбор фанетычна разнастайнага корпуса для начыткі TTS
```

---

## 3. Падсістэма сінтэзу маўлення (`belvoice.synth`)

Агульны паток даных у TTS-пайплайне:

```text
Сыры тэкст
   │
   ▼
[1. Нармалізацыя]         NormalizationSimple / NormalizationLLM (+ BelSplitter)
   │  (лічбы, абрэвіятуры, даты → словы)
   ▼
[2. Пазначэнне націскаў]  StressLLM → StressStat → StressNoHomographs → StressML → StressUsual
   │  (тэкст з камбінавальным акутам U+0301)
   ├─────────────────────────────────────────────┐
   ▼ (для phoneme-based TTS)                     ▼ (для grapheme/text-based TTS)
[3. Фанемізацыя (G2P)]    PhonemizationBelG2P    │
   │  (IPA-транскрыпцыя праз BelG2P/JVM)         │
   ▼                                             ▼
[4. Сінтэз маўлення]      TTSCoquiTTS            TTSOmniVoice
   │                                             │
   └──────────────────────┬──────────────────────┘
                          ▼
                    Аўдыяфайл (WAV)
```

### 3.1. Нармалізацыя і сегментацыя (`belvoice.synth.normalization`)

| Кампанент | Файл | Механізм працы | Рэсурсы |
|---|---|---|---|
| `NormalizationSimple` | `NormalizationSimple.py` | Простая пасімвальная замена лічбаў `0–9`, лацінскіх літар і `и`/`щ` на іх слоўнае/кірылічнае прадстаўленне. Для хуткіх тэстаў. | CPU, без залежнасцяў |
| `NormalizationLLM` | `NormalizationLLM.py` | Кантэкстная нармалізацыя праз `litellm.completion` (`temperature=0.0`) з сістэмным промптам для лічэбнікаў, дат, валют, адзінак вымярэння, URL, абрэвіятур і г.д. | Cloud API або лакальная LLM |
| `BelSplitter`, `SentenceInfo` | `splitter.py` | Сегментацыя тэксту на сказы і POS-тэгінг праз `stanza` (`'be'`). Правярае, ці засталіся ненармалізаваныя токены (`is_normalized`), і дае метад `convert_tts()` для канвертацыі міжпунктуацыйных фрагментаў з захаваннем знакаў прыпынку і прабелаў. | CPU/GPU (`stanza`) |

### 3.2. Каскад пазначэння націскаў (`belvoice.synth.stress`)

Усе модулі выкарыстоўваюць агульныя ўтыліты з `common.py`: рэгулярны выраз `WORD_PATTERN`, сімвал націску `STRESS_CHAR = "\u0301"`, індэксацыю па галосных (`set_stress_from_start`) і захаванне рэгістру першай літары (`word_match_case`). Кожны модуль пакідае без змен словы, у якіх ужо прысутнічае `\u0301`.

Рэкамендаваны парадак выкліку:

1. **`StressLLM` (`StressLLM.py`)** — кантэкстнае зняцце аманіміі амографаў праз LiteLLM:
   - Загружае загадзя аптымізаваныя промпты і варыянты для амографаў з `stresses-grammar_optimized.md`.
   - Аптымізацыі без выкліку LLM: адназначны запіс (1 варыянт), а таксама змешаны рэгістр (уласная назва vs агульны назоўнік) пасярод сказа (`_is_sentence_start`, `_fixed_stress_word`).
   - Для спрэчных слоў бярэ акно кантэксту `±25` слоў (`CONTEXT_WORDS_COUNT`), вылучае слова ў `[...]` і патрабуе ад мадэлі роўна адну літару варыянта (`A`/`B`/`C`/`D`). Падтрымлівае `reasoning_effort`, `extra_body` і `callback` прагрэсу.
2. **`StressStat` (`StressStat.py`)** — статыстычны слоўнік найбольш частотных націскаў амографаў (`stresses-stat.dawg2`, загружаецца праз `dawg.IntDAWG`). Закрывае амографы, якіх няма ў промптах `StressLLM`, або замяняе `StressLLM` у афлайн-рэжыме.
3. **`StressNoHomographs` (`StressNoHomographs.py`)** — дэтэрмінаваны слоўнік усіх адназначных словаформ з GrammarDB (`stresses-nohomographs.dawg2`, `dawg.IntDAWG`). Націскі не ставяцца на ненаціскныя словы са спісу `nienacisknyja.txt` (выключаюцца пры экспарце слоўніка).
4. **`StressML` + `StressML_model` (`StressML.py`, `StressML_model.py`)** — нейрасеткавы fallback для пазаслоўнікавых (OOV) слоў:
   - Архітэктура: 6-слойны char-Transformer энкодэр (`d_model=256`, `n_heads=8`, `max_len=48`) з выраўноўваннем па канцы слова (**left-padding**), двума пазіцыйнымі эмбэдынгамі (`pos_rev` ад канца слова для флексій/суфіксаў і `pos_fwd` ад пачатку для прэфіксаў) і **pointer-softmax** толькі па пазіцыях галосных (негалосныя маскіруюцца значэннем `-1e4`).
   - Дэфісныя словы разбіваюцца на часткі і апрацоўваюцца незалежна; `process_word()` вяртае `(слова_з_націскам, confidence)`.
   - Архітэктура ў `StressML_model.py` агульная для runtime-інферэнсу і трэніроўкі ў `tools/stress_ml/`. Вагі і слоўнік захоўваюцца ў `stress_ml.safetensors` і `stress_ml_config.json`.
5. **`StressUsual` (`StressUsual.py`)** — арфаграфічная эўрыстыка: ставіць націск на адзіную ў слове літару `о` або `ё` (беларускае аканне гарантуе, што яна націскная).

### 3.3. Фанемізацыя (`belvoice.synth.phonemization`)

- **`PhonemizationBelG2P` (`PhonemizationBelG2P.py`)** — мост Python → JVM праз `JPype1`.
- Пры першым запуску `start_jvm()` падымае JVM з JAR-бібліятэкамі `linguistics.BelG2P`, `linguistics.grammardb.common` і `morfologik-fsa`, якія аўтаматычна спампоўваюцца і кэшуюцца з Maven Central праз `pooch` (або бяруцца лакальна са зменнай асяроддзя `PHONEMIZATION_BELG2P_JAR`).
- Метад `convert(text)` выклікае Java-клас `org.alex73.fanetyka.impl.FanetykaText` і вяртае IPA-транскрыпцыю (`ft.ipa`).

### 3.4. Рухавікі сінтэзу (`belvoice.synth.tts`)

- **`TTSCoquiTTS` (`TTSCoquiTTS.py`)** — лакальны сінтэз на базе Glow-TTS + вакодэр HiFi-GAN (`alex73/BelarusianTTSviaCoquiTTS` з Hugging Face Hub). Прымае фанемы ад `PhonemizationBelG2P` і захоўвае WAV.
- **`TTSOmniVoice` (`TTSOmniVoice.py`)** — SOTA-мадэль `k2-fsa/OmniVoice` (`language="be"`) з кланаваннем голасу па ўбудаваным рэферэнсе (`tts-omnivoice/ref.wav` + эталонны тэкст з націскамі). Працуе непасрэдна з тэкстам з націскамі; пры `split_sentences=True` разбівае тэкст на сказы, сінтэзуе кожны асобна з перадачай прагрэсу ў `callback` і злучае WAV-файлы без перакадавання праз `ffmpeg -f concat -c copy`.

---

## 4. Падсістэма распазнавання маўлення (`belvoice.asr`)

Агульны паток даных у ASR-пайплайне:

```text
Аўдыяфайл (wav/mp3/ogg/opus/flac/aac/aiff)
   │
   ├── (просты шлях) ───────────────────────────────────────────┐
   │                                                            │
   ▼ (сегментаваны шлях)                                        │
[1. Split (VAD / Дыярызацыя)]  SplitPyannote / SplitSileroVAD   │
   │  → VoiceFile (JSON-спіс VoicePart: start, end, speaker_id) │
   ▼                                                            │
[2. Merge (Аптымізацыя частак)] MergeWindow / MergeGraph / Merge2
   │  → VoiceFile з аб'яднанымі сегментамі (напр., 8–10 хв)     │
   ▼                                                            ▼
[3. STT (Распазнаванне)]       STTNvidia / STTFacebook / STTWhisper / STTGemini / STTGeminiLive
   │  → VoiceFile з text / plain_text або суцэльны радок
   ▼
[4. ITN (Фарматаванне)]        ITNParagraphs
   │
   ▼
Гатовы тэкст / субцітры / анатаваны VoiceFile (JSON)
```

### 4.1. Агульная мадэль даных (`belvoice.asr.SplitData`)

- **`VoicePart`** — лёгкі пашыральны кантэйнер аднаго маўленчага сегмента. Усе палі захоўваюцца ў `__dict__` (нявызначаныя атрыбуты вяртаюць `None`), што дазваляе празрыста дадаваць і серыялізаваць карыстальніцкія палі разам са стандартнымі (`start`, `end`, `speaker_id`, `text`, `plain_text`).
- **`VoiceFile`** — прадстаўленне аўдыяфайла і спіса `segments: list[VoicePart]`:
  - **Серыялізацыя:** `save_to_json()` піша атамна праз часовы файл `.new` + `replace()`; `load_from_json()` валідуе наяўнасць і манатоннасць `start`/`end` (з допускам перакрыцця да 0.1 с).
  - **Аўдыя-ўтыліты праз `ffmpeg`:** `extract_wav()` / `segment2wav()` выразаюць і канвертуюць фрагмент у `16 kHz, mono, pcm_s16le` (часовы файл); `read_wav()` дэкадуе аўдыя наўпрост у `numpy.float32` праз `stdout`-паток `ffmpeg`.
  - **Аналітыка:** `dump_stat()` / `dump_stats()` выводзяць кванцілі (10/50/90%) працягласці сегментаў і паўз.

### 4.2. Сегментацыя і дыярызацыя (`belvoice.asr.split`)

- **`SplitPyannote` (`SplitPyannote.py`)** — працуе ў двух рэжымах: толькі VAD (`segmentation_only=True`, мадэль `pyannote/segmentation-3.0` з наладамі `onset`, `offset`, `min_duration_on`, `min_duration_off`) або поўная дыярызацыя спікераў (`segmentation_only=False`, `pyannote/speaker-diarization-community-1`, запаўняе `speaker_id`). Патрабуе аўтарызацыі Hugging Face і падтрымлівае `TORCH_DEVICE`.
- **`SplitSileroVAD` (`SplitSileroVAD.py`)** — хуткі афлайн VAD на мадэлі `silero-vad`. Чытае любы фармат аўдыя праз `ffmpeg`-паток `PCM f32le 16 kHz` і вяртае `VoiceFile` з дакладнасцю таймстэмпаў да мілісекунд.

### 4.3. Аб'яднанне і пераразбіўка сегментаў (`belvoice.asr.merge`)

Усе класы мадыфікуюць `VoiceFile.segments` на месцы (`merge(data)`), захоўваючы дакладныя межы зыходнага маўлення:

- **`MergeWindow` (`MergeWindow.py`)** — прагны алгарытм слізгальнага акна (па змаўчанні `8–10` хв): выбірае найдаўжэйшую паўзу `≥ min_pause` у межах акна з адкатам на запасную паўзу да пачатку акна.
- **`MergeGraph` (`MergeGraph.py`)** — глабальная аптымізацыя праз пошук найкарацейшага шляху (`networkx.shortest_path`) у накіраваным графе `DiGraph`, дзе кошт рабра балансуе штраф за лішні сегмент (`FIXED_ASR_COST`), узнагароду за даўжыню паўзы і штраф за недазапоўненасць максімальнай працягласці.
- **`Merge2` (`Merge2.py`)** — дзеліць паслядоўнасць сегментаў роўна на 2 часткі па найбольшай паўзе далей за 10% і 30 с ад краёў (выкарыстоўваецца для перанарэзкі праблемнага сегмента пры збоі LLM-ASR).

### 4.4. Рухавікі Speech-to-Text (`belvoice.asr.stt`)

| Клас | Рухавік / Мадэлі | Падтрымка метадаў | Асаблівасці |
|---|---|---|---|
| `STTNvidia` | Nvidia NeMo (`stt_be_fastconformer_hybrid_large_pc`, `conformer_transducer`, `conformer_ctc`) | `transcript_file`, `transcript_parts`, `transcript_part` | Лакальны CPU/GPU (`TORCH_DEVICE`), налада `att_context_size` (`rel_pos_local_attn`) для доўгіх файлаў, батчынг. |
| `STTFacebook` | Meta Omnilingual ASR (`omniASR_LLM_Unlimited_*_v2`, `bel_Cyrl`) | `transcript_file`, `transcript_parts` | Лакальны GPU, дакладная фанетычная перадача без пунктуацыі (падыходзіць для дыялектнага маўлення). |
| `STTWhisper` | `faster-whisper` (`large-v3` і інш.) | `transcript_file` | Аўтавыбар `cuda/float16` або `cpu/float32`, убудаваны `vad_filter`, беларускі `initial_prompt`. |
| `STTGemini` | Google GenAI (`google-genai`, напр. `gemini-3.1-flash-lite`, `gemini-3.5-transcribe`) | `transcript_file`, `transcript_parts`, `transcript_part`, `transcript_parts_with_timestamps` | Загрузка аўдыя праз Files API (з абавязковым выдаленнем пасля запыту). Падтрымлівае як стандартны `models.generate_content`, так і `interactions.create` (`audio_transcription_config`). У рэжыме `transcript_parts_with_timestamps` замяняе доўгі сегмент на дробныя `VoicePart` па строга правераных JSON-таймстэмпах. |
| `STTGeminiLive` | Google GenAI Live API (`gemini-3.5-transcribe-live`) | `transcript_file`, `transcript_parts`, `transcript_part` | Асінхронны двухбаковы стрымінг PCM 16 kHz (`asyncio`), ручны VAD (`ActivityStart`/`ActivityEnd`), паскарэнне перадачы (`play_speed`), даданне 3 с цішыні ў канцы, апрацоўка прамежкавых (`interim_input_transcription`) і фінальных вынікаў з таймаутам. |

### 4.5. Зваротная нармалізацыя (`belvoice.asr.itn`)

- **`ITNParagraphs` (`ITNParagraphs.py`)** — аднаўленне лагічнага падзелу на абзацы праз LiteLLM (`temperature=0.0`):
  - Разбівае тэкст на сказы па знаках канца сказа, нумаруе іх тэгамі `{{{id}}}` і адпраўляе батчамі (`batch_size=50`).
  - Мадэль вяртае JSON-масіў ідэнтыфікатараў сказаў, якія пачынаюць новы абзац. Рэалізаваны паўторы з экспаненцыйнай паўзай (да 3 спроб), ачыстка markdown-абгортак і аўтакарэкцыя, калі LLM вярнула лакальную нумарацыю батча замест глабальнай.

---

## 5. Афлайн-інструменты і канвеер падрыхтоўкі даных (`tools/`)

Афлайн-кампаненты трансфармуюць знешнія лінгвістычныя базы ў артэфакты, якія пастаўляюцца ў складзе пакета `belvoice`:

```text
  GrammarDB (XML)        Тлумачальны слоўнік (HTML/MD)      Частотны спіс амографаў
    │     │     │                     │                                │
    │     │     └──────────┬──────────┘                                │
    │     │                ▼                                           ▼
    │     │   [tools/export_grammardb (Java 25)]          [tools/export_grammardb2 (Python)]
    │     │    ├─ ExportStressHomographsGrammar + ParseTlum            │
    │     │    │    → stresses-grammar.md                              │
    │     │    │    → (аптымізацыя праз LLM-настаўніка)                │
    │     │    │    → framework/.../stresses-grammar_optimized.md      │
    │     │    ├─ ExportStressNoHomographs → stresses-nohomographs.tsv─┤ ExportStressNoHomographs2.py
    │     │    │                                                       │   → framework/.../stresses-nohomographs.dawg2
    │     │    └─ ExportStressML → tools/stress_ml/stress.list         └ ExportStressStat.py
    │                                         │                            → framework/.../stresses-stat.dawg2
    │                                         ▼
    │                           [tools/stress_ml (PyTorch)]
    │                             data.py + train.py + StressML_model
    │                                         │
    │                                         ▼
    │                           framework/.../stress_ml.safetensors
    │                           framework/.../stress_ml_config.json
    │
    ▼
[tools/TTS-corpus (Java 25 + BelG2P)]
  ├─ dictionary/* → dictionary.tsv (фанетычныя і графемныя метрыкі слоў і пар слоў)
  └─ corpus/CreateCorpus → прагны адбор сказаў для корпуса TTS
```

### Кампаненты `tools/`

1. **`tools/export_grammardb` (Java 25, Maven)**  
   Выкарыстоўвае `linguistics.grammardb.reader`, `jsoup` і `gson`:
   - `GrammarDBStressReader` — чытае парадыгмы GrammarDB і падзяляе словаформы на адназначныя і амографы.
   - `ExportStressNoHomographs` — экспартуе `stresses-nohomographs.tsv` (`слова\tіндэкс_галоснай`), выключаючы словы са спісу `nienacisknyja.txt`.
   - `ExportStressHomographsGrammar` + `ParseTlum` — спалучае граматычныя апісанні з тлумачальнымі артыкуламі для генерацыі нарыхтовак промптаў `StressLLM`.
   - `ExportStressML` — экспартуе `stress.list` у фармаце `PDG_ID:форма1;форма2;...` для навучання `StressML`.
   - `ExportStressStat` — экспартуе статыстычны спіс амографаў у JSON (папярэдні фармат перад пераходам на `.dawg2`).

2. **`tools/export_grammardb2` (Python)**  
   Кампілюе тэкставыя спісы ў кампактныя бінарныя структуры `dawg.IntDAWG` для хуткага пошуку з мінімальным спажываннем памяці:
   - `ExportStressNoHomographs2.py` → `framework/belvoice/synth/stress/stresses-nohomographs.dawg2`
   - `ExportStressStat.py` → `framework/belvoice/synth/stress/stresses-stat.dawg2`

3. **`tools/stress_ml` (Python, PyTorch, safetensors)**  
   Канвеер навучання мадэлі `StressML_model` (імпартаванай напрамую з `belvoice.synth.stress.StressML_model`):
   - `data.py` — парсінг `stress.list`, разбіццё дэфісных слоў, выключэнне амографаў з трэніроўкі ў асобны eval-slice, **lemma-disjoint** падзел train/val/test па `PDG_ID`, узважванне парадыгм `1/√N`, аугментацыя «шум у корань» і кэшаванне ў `.corpus_cache.pkl`.
   - `train.py` — навучанне з AdamW, cosine LR з warmup, masked label smoothing толькі па галосных, EMA-вагамі і early stopping па lemma-disjoint val-дакладнасці на нетрывіяльных словах. Захоўвае `stress_ml.safetensors` і `stress_ml_config.json` непасрэдна ў каталог фрэймварка.

4. **`tools/TTS-corpus` (Java 25, Maven)**  
   Праграма для стварэння мінімальнага па аб'ёме, але максімальна фанетычна разнастайнага тэксту для запісу дыктарам корпуса TTS:
   - **Модуль слоўніка (`dictionary`):** `GrammarWordLoader` загружае слоўнікавыя формы з GrammarDB (~1.2M слоў), `BoundaryClustering` кластэрызуе словы па «галаве» і «хвасце» для аналізу сутыкаў без $N \times N$ перабору, `G2PService` (праз `linguistics.BelG2P`) і `FeatureExtractor` вылучаюць дыфоны, трыфоны, фанетычныя правілы і графемныя n-грамы, а `DictionaryStore` захоўвае вынік у `dictionary.tsv`.
   - **Модуль адбору (`corpus`):** `CreateCorpus` рэалізуе прагны алгарытм (Greedy Algorithm) адбору сказаў з прыярытэтам пакрыцця дыфонаў (вага `100.0`) над трыфонамі (вага `10.0`).

---

## 6. Знешнія залежнасці, канфігурацыя і зменныя асяроддзя

| Параметр / Інструмент | Дзе выкарыстоўваецца | Прызначэнне |
|---|---|---|
| `GEMINI_API_KEY` | `STTGemini`, `STTGeminiLive`, LiteLLM-модулі (пры выбары Gemini) | Ключ аўтарызацыі Google Gemini API |
| Зменныя правайдэраў LiteLLM (напр. `OPENROUTER_API_KEY`, `OPENAI_API_KEY`) | `NormalizationLLM`, `StressLLM`, `ITNParagraphs` | Ключы аўтарызацыі адпаведных LLM-правайдэраў |
| `TORCH_DEVICE` | `STTNvidia`, `SplitPyannote` | Прылада выканання PyTorch (напр. `cuda`, `mps`, `cpu`) |
| `PHONEMIZATION_BELG2P_JAR` | `PhonemizationBelG2P` | Шлях да лакальнага JAR BelG2P замест аўтаспампоўкі з Maven Central |
| Hugging Face Token (`HF_TOKEN` / лакальны логін) | `SplitPyannote` | Доступ да закрытых мадэляў `pyannote/*` |
| `ffmpeg` (сістэмная ўтыліта) | `VoiceFile`, `SplitSileroVAD`, `STTFacebook`, `TTSOmniVoice` | Дэкадаванне, нарэзка і склейванне аўдыя |
| Java / JVM | `PhonemizationBelG2P`, `tools/export_grammardb`, `tools/TTS-corpus` | Выкананне BelG2P праз JPype1 і Java-інструментаў |

---

## 7. Зборка, прыклады і тэставанне

- **Пакаванне Python (`pyproject.toml`):** выкарыстоўваецца `setuptools` з карнявым каталогам пакета `framework` (`requires-python = ">=3.12"`). Праз `tool.setuptools.package-data` у дыстрыбутыў уключаюцца ўбудаваныя артэфакты (`*.dawg2`, `*.wav`, `*.json`, `*.safetensors`).
- **Прыклады (`framework_examples/`):** асобныя сцэнары запуску для кожнага модуля ASR, TTS, нармалізацыі, пазначэння націскаў і фанемізацыі, а таксама набор тэставых аўдыяфайлаў (`test_asr/test.*`).
- **Тэсты:**
  - `tests/synth/stress/` — `pytest`-тэсты для `StressLLM` (праверка логікі рэгістру, абыходу LLM і callback-аў з мокамі) і `PhonemizationBelG2P` (інтэграцыйная праверка канвертацыі ў IPA).
  - `tools/TTS-corpus/src/test/java/` — JUnit 5 тэсты для `CreateCorpus`, `Dictionary` і `TokenStr`.
