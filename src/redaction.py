"""
redaction.py

Placeholder-safe text replacement, a filter for extracted values that are ordinary words, and a backstop
(fixed patterns plus a doctor-title rule) for PII the LLM schema does not cover or the model missed.
Used only when the opt-in switches SAFE_TEXT_MATCHING / REGEX_BACKSTOP are on (see config/rambam.yaml);
the default config keeps the old plain str.replace behaviour, so outputs of past runs stay reproducible.
"""

import collections
import re
from typing import Iterable, NamedTuple

# Only the exact markers this pipeline writes, e.g. [REDACTED_DOCTOR_NAME], [DATE_DAY_-45],
# [ANONYMIZATION_ERROR]. A looser pattern would also protect bracketed text in the note itself, such as
# "seen by [SMITH]", which then could never be redacted.
PLACEHOLDER = re.compile(r"\[(?:REDACTED_[A-Z_]+|DATE_(?:DAY|MONTH|YEAR)_-?\d+|ANONYMIZATION_ERROR)\]")

HEBREW_PREFIXES = "ובכלמשה"
LETTER = r"[^\W\d_]"  # any Unicode letter (Hebrew or Latin)

# Clinical phrases with a name-like word inside (a device named after a person, a Hebrew word that is
# also a name). They are never replaced, like placeholders; the same word elsewhere in the note still is.
# Found in the HY notes, where the model extracted "אחמד" (Ahmed valve), "פארה פוביאלי" (parafoveal)
# and "חוסה" (an institution's resident) as names. Non-capturing groups only (used inside re.split).
PROTECTED_PHRASES = [
    r"מסתם\s+(?:\S+\s+)?אחמד", r"אחמד\s+(?:valve|ואלב|ולב)", r"ahmed\s+valve", r"ע\"?ש\s+אחמד",
    r"(?:פארה|פארא|פרא|פרה)[\s-]*פו?ביאל[א-ת]*", r"parafoveal",
    r"חוסה\s+(?:ב?מוסד|הלוקה)",
]
PROTECTED = re.compile("|".join(f"(?i:{p})" for p in PROTECTED_PHRASES))
SHIELD = re.compile(f"(?:{PLACEHOLDER.pattern})|{PROTECTED.pattern}")

# Ordinary words the model extracted as names or places in the HY notes (review of all ~860 distinct
# extracted values, 2026-11-14). An extracted value made only of these words, numbers and single letters
# is no identifier and is not replaced (is_ordinary_value). Lower case; never put a real name here.
NEVER_REDACT = frozenset({
    # weeks, healthy, background, "usually", her words
    "שב'", "שב", "שבועות", "בריאה", "בריא", "בריאהץ", "ברקע", "ברקערקע", "בדכ", 'בדר"כ', "בדרכ", "בדר", "בדר''כ",
    'דב"כ', "לדבריה", "דבריה",
    # injector, complains, was discussed, series, poor, will come, postponed, reported, urgent, maybe
    "מזריק", "מזרוק", "מזריקה", "מלינה", "דוינה", "לסדרת", "ירוד", "יגיע", "נדחה", "נמסר", "דחוף", "יתכן",
    # son/daughter: a value "בן" alone turned "בן 60" into "[NAME] 60" and hid the age from the backstop
    "בן", "בת", "לבן", "לבת", "הבן", "הבת", "בנה", "בןבן", "הילדה",
    # in light of
    "לאור",
    # clinical words, drugs, lenses, devices
    "טלמדיסין", "טלהמדסן", "פומית", "ססטמית", "סיסטמית", "צלולה", "ביוטרקס", "נפטזן", "גילניה", "פמפירה",
    "areds", "indirect", "down", "sd", "t&e", "סולקוס", "לימדוד", "מגוריה", "עמוסה", "דרוזן", "מקולה",
    "ריינר", "rayner", "ryner", "טורית", "מולטיפורל", "seelens", "malyugin", "רסנטי", "דרמטוכלזיס", "גריאטר",
    "מוחמה", "קרנית", "אצווה", "חדר", "מתקפת", "סייבר", "לא", "מרגישטוב", "מילה",
    # "our institution" (the hospital the data comes from), resident of, generic clinic words
    "מוסדנו", "מוסדינו", "במוסדנו", "מוסדנוב", "מודסנו", "מוסנו", "מוסדני", "מודסינו", "מוסידנו", "מוסדשנו",
    "דייר", "דיירת", "מוסד", "מעון", "retina", "clinic", "מרפאת", "רשתית", "דרכי", "הדמע", "פרונטלי", "קוצבים",
    "אובאיטיס", "עדשות", "מתקדמות",
})


def _norm(token: str) -> str:
    return token.strip(".,;:()[]{}!?").lower()


def is_ordinary_value(value) -> bool:
    """
    True if an extracted name/location cannot identify anyone, so it must not be replaced.

    That is a lone letter without digits ("ח": the plain-match fallback of replace_text_value would cut
    that letter out of every word), or a value made only of NEVER_REDACT words, numbers and single letters
    ("שב'", "6 שב'", "שב'-נדחה", "בריאה"). Numbers alone (a ZIP code, a phone) are still replaced.
    """
    value = str(value)
    if sum(ch.isalpha() for ch in value) < 2 and not any(ch.isdigit() for ch in value):
        return True
    tokens = [_norm(t) for t in re.split(r"[\s\-–/]+", value) if _norm(t)]
    return (any(t in NEVER_REDACT for t in tokens)
            and all(t in NEVER_REDACT or sum(ch.isalpha() for ch in t) <= 1 for t in tokens))


def sub_outside_placeholders(pattern: re.Pattern, repl, text: str) -> tuple[str, int]:
    """
    re.subn, but never inside an existing placeholder or a PROTECTED_PHRASES phrase.

    Why: placeholders are made of letters, so a short name matched case-insensitively ("Red", "Day")
    would otherwise break "[REDACTED_PHONE]" into "[[REDACTED_DOCTOR_NAME]ACTED_PHONE]", which the
    leak audit and downstream code can no longer recognise.
    """
    parts = re.split(f"({SHIELD.pattern})", text)
    total = 0
    for i in range(0, len(parts), 2):  # even indices are the text between placeholders
        parts[i], n = pattern.subn(repl, parts[i])
        total += n
    return "".join(parts), total


def _flexible(value: str) -> str:
    """Pattern for a value that tolerates any run of whitespace between its words."""
    return r"\s+".join(re.escape(word) for word in value.split())


def replace_text_value(text: str, value: str, tag: str) -> tuple[str, int]:
    """
    Replace a name or location, without cutting it out of longer words when it is short.

    Values of <= 3 letters (e.g. "Tal") hit inside other words ("Talmud"), so they must stand as a
    whole word; up to 3 Hebrew prefix letters (ו ב כ ל מ ש ה, as in "מחיפה") may stick to the left and
    are kept. If that finds nothing, fall back to a plain match: damaging a word is better than leaking
    a name that a lost line break glued to the next word. Longer values rarely collide, so a plain match
    (whitespace- and case-tolerant) is used directly.
    """
    if not value.split():
        return text, 0
    plain = re.compile(_flexible(value), re.IGNORECASE)
    if sum(ch.isalpha() for ch in value) <= 3:
        whole_word = re.compile(
            rf"(?<!{LETTER})([{HEBREW_PREFIXES}]{{0,3}}){_flexible(value)}(?!{LETTER})", re.IGNORECASE
        )
        text, n = sub_outside_placeholders(whole_word, lambda m: m.group(1) + tag, text)
        if n:
            return text, n
    return sub_outside_placeholders(plain, tag, text)


def age_pattern(age) -> re.Pattern:
    """
    The age as a whole number only.

    Plain str.replace also hit the same digits inside other numbers (age 71 -> "VA 0.71", "6/71",
    "IOP 171", "3.4.71"), which damaged ~7.5% of age tags in the HY clinic notes.
    """
    return re.compile(rf"(?<!\d)(?<!\d[./,]){re.escape(str(age))}(?!\d)(?![./,]\d)")


def _valid_israeli_id(digits: str) -> bool:
    """Israeli ID check digit (Luhn-like): weights 1,2,1,2,...; digits of each product are summed."""
    digits = digits.zfill(9)
    total = 0
    for i, ch in enumerate(digits):
        product = int(ch) * (1 if i % 2 == 0 else 2)
        total += product - 9 if product > 9 else product
    return total % 10 == 0


# The LLM schema has no field for phones, emails or URLs, and the model also misses some IDs and ages.
# These patterns run after the LLM values, outside placeholders, and only when REGEX_BACKSTOP is on.
# A "." or "/" next to the number blocks a match only when a digit follows it ("0.5", "6/12"): a plain
# "(?![\d./])" also refused every phone at the end of a sentence (329 HY cells kept "04-...." + ".").
PHONE = re.compile(r"(?<!\d)(?<!\d[./])(?:\+972[-\s]?|0)(?:5\d|7\d|[2-489])[-\s]?\d{3}[-\s]?\d{4}(?!\d)(?![./]\d)")
# The domain must end in letters (.com, .co.il): notes use "@" in measurements such as "0.5@12.3".
EMAIL = re.compile(r"[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")
# Stops before spaces and brackets, and never ends on punctuation, so "see www.x.org, then" keeps the comma.
URL = re.compile(r"(?:https?://|www\.)[^\s()<>\[\]\"']*[^\s()<>\[\]\"'.,;:!?]", re.IGNORECASE)
ID_CANDIDATE = re.compile(r"(?<!\d)(?<!\d[./])\d{8,9}(?!\d)(?![./]\d)")
# The age may have a decimal part ("בן 4.2 שנים", common in children's notes); the whole number is replaced.
AGE_PHRASE = re.compile(
    rf"(?<!{LETTER})(בן|בת|גיל|גילו|גילה|age|aged)(\s*)(\d{{1,3}}(?:[.,]\d{{1,2}})?)(?!\d)(?![./,]\d)", re.IGNORECASE
)

# --- doctor names after a title ---------------------------------------------------------------------
# The model misses some names after a title ("פרופ פלוני", "דר אלמוני"). A title must not follow a
# letter other than up to 2 Hebrew prefix letters ("לד"ר", "ופרופ'"), else "פרופילקטי" and "פרופטוזיס"
# match. "פרופ" and bare "דר" without "'" or "." count only before whitespace; bare "דר" also means
# "lives", and then the word after it is usually a common word, which the title rule keeps.
# A name word is never itself a title, so "ד"ר X ד"ר Y" finds both names.
TITLE = (rf"(?<!{LETTER})(?:[{HEBREW_PREFIXES}]{{0,2}}(?:ד[\"״']{{1,2}}ר|דר'|דוקטור|פרופסור|פרופ'|פרופ\.|פרופ(?=\s)|דר(?=\s))"
         rf"|(?i:dr)\.?(?=\s)|(?i:prof)\.?(?=\s))")
NAME_WORD = r"[א-תA-Za-z][א-תA-Za-z'\"״׳]*"
TITLE_NAME = re.compile(rf"({TITLE})(\s*)(?!{TITLE})({NAME_WORD})(?:(\s+)(?!{TITLE})({NAME_WORD}))?")
AFTER_DOCTOR_TAG = re.compile(rf"(\[REDACTED_DOCTOR_NAME\])(\s+)({NAME_WORD})")
_TITLE_ONLY = re.compile(rf"^(?:{TITLE})$|^(?:דר|פרופ|dr|prof)\.?$", re.IGNORECASE)
NAME_PREFIXES = {"בן", "אבו", "אל", "בר", "abu", "ben", "el", "van", "de"}  # "ד"ר בן פלוני": take the next word too
COMMON_MIN_USES = 20         # a word used at least this often in the input ...
COMMON_MAX_AFTER_TITLE = 0.2  # ... and less than this share of the time right after a title is no name
LEXICON_MIN_COUNT = 2        # a token the model put in a doctor name at least this often
DOCTOR_TAG = "[REDACTED_DOCTOR_NAME]"


class NameStats(NamedTuple):
    """Counts over one input file, used by the doctor-title backstop. Held in memory only (the lexicon has names)."""
    common_words: frozenset
    doctor_lexicon: frozenset


def build_name_stats(texts: Iterable[str], extractions: Iterable[dict]) -> NameStats:
    """
    Common words and the doctor lexicon of one input file.

    Common words: used >= COMMON_MIN_USES times and < COMMON_MAX_AFTER_TITLE of the time right after a
    title. Frequency alone is not enough: the surname of a doctor who signs many notes is frequent too,
    but nearly always follows a title. The title rule keeps a common word ("ד"ר ... תכנית") and redacts
    any other. Doctor lexicon: tokens of model-extracted doctor names (>= LEXICON_MIN_COUNT times, not
    common, not in NEVER_REDACT); used to complete a surname the model left out.
    """
    count, after_title = collections.Counter(), collections.Counter()
    for text in texts:
        count.update(re.findall(NAME_WORD, text))
        after_title.update(m.group(3) for m in TITLE_NAME.finditer(text))
    common = frozenset(w for w, n in count.items()
                       if n >= COMMON_MIN_USES and after_title[w] / n < COMMON_MAX_AFTER_TITLE)
    lexicon = collections.Counter()
    for extraction in extractions:
        if "raw_response" in extraction:
            continue
        value = extraction.get("doctor_name")
        for item in value if isinstance(value, list) else [value]:
            if item is None:
                continue
            lexicon.update(t for t in re.findall(NAME_WORD, str(item)) if len(t) >= 2 and not _TITLE_ONLY.match(t))
    doctor_lexicon = frozenset(w for w, n in lexicon.items()
                               if n >= LEXICON_MIN_COUNT and w not in common and w not in NEVER_REDACT)
    return NameStats(common, doctor_lexicon)


def redact_doctor_names(text: str, stats: NameStats = None) -> str:
    """
    Redact names after a doctor title, and a surname right after a redacted doctor name.

    The word after a title is redacted unless it is a common word (or NEVER_REDACT); a surname prefix
    takes the next word with it. A second word is redacted only if it is in the doctor lexicon, and so is
    the word after "[REDACTED_DOCTOR_NAME]": the next word there is usually תכנית, עין or תאריך.
    Without stats (single notes, the evaluation) every word after a title except NEVER_REDACT is redacted.
    """
    common = stats.common_words if stats else frozenset()
    lexicon = stats.doctor_lexicon if stats else frozenset()

    def title_repl(m):
        title, space1, word1, space2, word2 = m.groups()
        if _norm(word1) in NAME_PREFIXES and word2 is not None and word2 not in common:
            return f"{title}{space1}{DOCTOR_TAG}{space2}{DOCTOR_TAG}"
        if word1 in common or _norm(word1) in NEVER_REDACT:
            return m.group(0)
        out = f"{title}{space1}{DOCTOR_TAG}"
        if word2 is not None:
            out += space2 + (DOCTOR_TAG if word2 in lexicon else word2)
        return out

    text, _ = sub_outside_placeholders(TITLE_NAME, title_repl, text)
    return AFTER_DOCTOR_TAG.sub(lambda m: m.group(1) + m.group(2) + (DOCTOR_TAG if m.group(3) in lexicon else m.group(3)),
                                text)


def apply_regex_backstop(text: str, stats: NameStats = None) -> tuple[str, list[str]]:
    """Redact PII found by fixed patterns; returns the text and the names of the patterns that hit."""
    hits = []
    # Emails and URLs first: they can contain digit runs that look like phones or IDs.
    steps = [
        ("email", EMAIL, "[REDACTED_EMAIL]"),
        ("url", URL, "[REDACTED_URL]"),
        ("phone", PHONE, "[REDACTED_PHONE]"),
        ("id", ID_CANDIDATE, lambda m: "[REDACTED_PATIENT_ID]" if _valid_israeli_id(m.group()) else m.group()),
        ("age", AGE_PHRASE, lambda m: f"{m.group(1)}{m.group(2)}[REDACTED_PATIENT_AGE]"),
    ]
    for name, pattern, repl in steps:
        new_text, _ = sub_outside_placeholders(pattern, repl, text)
        if new_text != text:
            hits.append(f"backstop:{name}")
        text = new_text
    new_text = redact_doctor_names(text, stats)
    if new_text != text:
        hits.append("backstop:doctor")
    return new_text, hits
