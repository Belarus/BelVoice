import litellm
import re

litellm.suppress_debug_info = True

from litellm import completion
from .chars_normalization import normalize_chars


class NormalizationLLM:
    """
    See models list on the https://models.litellm.ai/
    Usually, you need to set LLM's token into some env variable.
    """

    def __init__(self, model_name: str, reasoning_effort: str = None):
        self._model_name = model_name
        self._reasoning_effort = reasoning_effort

    """
    Prompt, based on the from https://arxiv.org/abs/2511.03080v1
    """
    PROMPT = """
    You are an accurate text normalizer for Belarusian language. Your task is to normalize unstandardized text from the following categories to truly reflects how the real speech is, based on the context:
    - Cardinal
    - Date
    - Decimal
    - Ordinal
    - Fraction
    - Time
    - Currency
    - Unit (Measure)
    - Electronic Address (URL or Email)
    - Initialism or Acronym
    - ISBN
    - Roman Numeral
    - Telephone
    - Sports Score
    - Mathematical Expression
    - Symbol
    - Abbreviation
    - Chemical Formula
    - Legal Reference
    - Vehicle or Product Code
    - Geographic Coordinates
    - Version Number
    - License Plate or Serial Number
    - Musical Notation
    - Stock Ticker
    - Biological Classification
    - Address
    - Other unnormalized text
    
    Some important rules:
    - When normalizing acronyms, spell out to their full forms for clarity, except when the acronym is a widely recognized and pronounceable name (e.g. “NASA” or “NASCAR”). In those cases, keep the acronym as-is and pronounce it as a word.
    - If the acronym combines a letter and a word, split accordingly.
    - Convert punctuation that is spoken aloud into words. For example, write ‘dot’ instead of a period in URLs and emails.
    - To ensure clarity, segment compound words, websites and file names into recognizable component words rather than keeping them as a whole word.
    - Symbols in a file name should be read as is.
    - Common file extensions (.jpeg, .jpg, .txt, etc) should be spoken out. Uncommon file extensions should be spelled out.
    
    DO NOT include any extra commentary, greetings, or explanations in your output. Only return the revised text.
    """

    def normalize(self, text_to_normalize: str, force_normalization: bool = False) -> str:
        if not force_normalization and not self.needs_text_normalization(text_to_normalize):
            return text_to_normalize

        messages = [
            {"role": "system", "content": self.PROMPT},
            {"role": "user", "content": text_to_normalize}
        ]

        response = completion(
            model=self._model_name,
            messages=messages,
            temperature=0.0  # Use 0.0 for factual/deterministic tasks like normalization
        )
        return normalize_chars(response.choices[0].message.content)

    # Ніжэй рэалізавана праверка ці патрабуе сказ нармалізацыі.

    # --- Налады дазволеных сімвалаў ---

    # Усе варыянты апострафаў, якія могуць сустракацца ў беларускіх тэкстах
    APOSTROPHES = "\u02bc\u0027\u2019"

    # Усе сімвалы націску
    STRESS_MARKS = "\u0301\u00b4"

    # Поўны спіс тэкставай пунктуацыі (паўзы, інтанацыя, двукоссі, дужкі, працяжнікі):
    # - . , ? ! : ; …
    # - усе тыпы двукоссяў: " « » „ “ ” ‚ ‘ ’
    # - дужкі: ( ) [ ] { }
    # - злучок і працяжнікі: - \u2010 (‐) \u2012 (‒) \u2013 (–) \u2014 (—) \u2015 (―)
    # Спецсімвалы (%, /, &, @, #, *, №, $, +, =, °, §) сюды НЕ ўключаны, каб яны лавіліся як патрабуючыя нармалізацыі.
    ALLOWED_PUNCTUATION = (
        ".,?!:;…\"«»„“”‚‘’()[]{}-"
        "\u2010\u2012\u2013\u2014\u2015"
    )

    # 1. «Белы спіс» дазволеных сімвалаў (збіраецца дынамічна з блокаў вышэй).
    #    `re.escape` бяспечна экраніруе ўсе спецыяльныя для рэгулярак сімвалы (кшталту -, [, ], ?).
    DISALLOWED_CHARS_RE = re.compile(
        rf"[^а-яёіўА-ЯЁІЎ\s{re.escape(APOSTROPHES + STRESS_MARKS + ALLOWED_PUNCTUATION)}]"
    )

    # Дапаможныя рэгулярныя выразы для падрыхтоўкі часовай копіі тэксту
    STRESS_MARKS_RE = re.compile(f"[{re.escape(STRESS_MARKS)}]")
    APOSTROPHES_RE = re.compile(f"[{re.escape(APOSTROPHES)}]")

    # 2. Спецыфічныя рускія літары, якіх не бывае ў беларускай мове.
    NON_BELARUSIAN_CYRILLIC_RE = re.compile(r"[ищъИЩЪ]")

    # 3. Абрэвіятуры ў верхнім рэгістры (БДУ, ААН, ХХІ).
    ALL_CAPS_WORD_RE = re.compile(r"\b[А-ЯЁІЎ]{2,}\b")

    # 4. Кропка паміж малымі літарамі без прабелу (г.зн., т.зв., г.д.).
    DOT_INSIDE_WORD_RE = re.compile(r"[а-яёіў]\.[а-яёіў]")

    # 5. Кароткае слова (1–4 літары) з кропкай перад словам з малой літары («гл. далей»).
    SHORT_WORD_BEFORE_LOWER_RE = re.compile(r"\b[а-яёіўА-ЯЁІЎ]{1,4}\.\s+[а-яёіў]")

    # 6. Тыповыя скароты з галоснымі і кропкай («вул. Якуба Коласа», «Мінская вобл.»).
    COMMON_DOT_ABBR_RE = re.compile(
        r"\b(?:вул|вобл|напр|гадз|праф|акад|тав|руб|кап|аг|сял|тыс)\.(?=\s|$)",
        re.IGNORECASE,
    )

    # 7. Змяшаны рэгістр унутры слова («БелТА», «БелАЗ»).
    CAMEL_CASE_RE = re.compile(r"[а-яёіў][А-ЯЁІЎ]")

    # 8. Вылучэнне слоў (уключаючы стандартны апостраф пасля ўніфікацыі).
    WORD_TOKENS_RE = re.compile(r"[а-яёіўА-ЯЁІЎ']+")

    BELARUSIAN_VOWELS = set("аеёіоуыэюяАЕЁІОУЫЭЮЯ")
    VALID_VOWELLESS_WORDS = {"з", "ў", "б", "ж"}

    def needs_text_normalization(self, text: str) -> bool:
        """
        Правярае, ці патрабуе сказ нармалізацыі (лічбы, спецсімвалы, скароты, абрэвіятуры).
        Дазваляе любую тэкставую пунктуацыю, розныя варыянты апострафаў і знакі націску.
        """
        # Пустыя радкі не патрабуюць нармалізацыі.
        if not text or not text.strip():
            return False

        # Праверка «белага спісу» сімвалаў на арыгінальным тэксце.
        # На гэтым этапе дазволены беларускія літары, націскі, розныя апострафы і ўся тэкставая пунктуацыя.
        # Спрацуе толькі на лічбы (0-9), лацініцу (a-z), матэматычныя/валютныя/спецсімвалы (%, /, №, +, °, $).
        if self.DISALLOWED_CHARS_RE.search(text):
            return True

        # Падрыхтоўка чыстай копіі тэксту толькі для далейшых праверак.
        # 1) Выдаляем знакі націску, каб слова «до́м» ці «сця́г» не разрывалася ўнутры на дзве часткі.
        # 2) Зводзім усе варыянты апострафаў да аднаго `'`, каб словы кшталту «п’еса» ці «кампʼютар»
        #    успрымаліся далей як адзінае суцэльнае слова.
        clean_text = self.STRESS_MARKS_RE.sub("", text)
        clean_text = self.APOSTROPHES_RE.sub("'", clean_text)

        # Пошук рускіх літар (и, щ, ъ), якія трапляюць у дыяпазон а-я ў Unicode.
        if self.NON_BELARUSIAN_CYRILLIC_RE.search(clean_text):
            return True

        # Пошук абрэвіятур у верхнім рэгістры (БДУ, ЗША, ХХІ).
        # Улічваем `not clean_text.isupper()`, каб не рэагаваць на загалоўкі, напісаныя цалкам капсам.
        if not clean_text.isupper() and self.ALL_CAPS_WORD_RE.search(clean_text):
            return True

        # Пошук скаротаў з кропкай унутры сказа («г.зн.», «т.зв.», «гл. далей»).
        if self.DOT_INSIDE_WORD_RE.search(clean_text) or self.SHORT_WORD_BEFORE_LOWER_RE.search(clean_text):
            return True

        # Пошук частых беларускіх скаротаў з галоснымі перад кропкай («вул.», «вобл.»).
        if self.COMMON_DOT_ABBR_RE.search(clean_text):
            return True

        # Пошук слоў са змяшаным рэгістрам («БелТА», «БелАЗ»).
        if self.CAMEL_CASE_RE.search(clean_text):
            return True

        # Пошук слоў без галосных літар (млн, кг, г, ст, пр, т).
        for raw_word in self.WORD_TOKENS_RE.findall(clean_text):
            # Прыбіраем адзіночныя двукоссі/апострафы па краях слова (напрыклад, у выразе ‘слова’)
            word = raw_word.strip("'")
            if not word:
                continue

            has_vowel = any(char in self.BELARUSIAN_VOWELS for char in word)
            if not has_vowel and word.lower() not in self.VALID_VOWELLESS_WORDS:
                return True

        # Усе праверкі пройдзены: у сказе толькі нармальныя словы, націскі і пунктуацыя.
        return False
