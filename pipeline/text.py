"""Shared functions that clean text, guess its language and compare it. They are used by both the
job and the CV steps.
"""
import html
import re
import unicodedata

# --- J2 / C1: clean text -------------------------------------------------------------------

HTML_TAGS = (  # real HTML tag names, so words like <Python> are kept
    "a|abbr|article|aside|b|big|blockquote|body|br|button|center|code|col|colgroup|dd|del|div|dl|"
    "dt|em|figcaption|figure|font|footer|form|h[1-6]|head|header|hr|html|i|iframe|img|input|ins|"
    "label|li|link|meta|nav|ol|p|path|pre|s|section|small|span|strike|strong|sub|sup|svg|table|"
    "tbody|td|tfoot|th|thead|title|tr|tt|u|ul"
)
SCRIPT_STYLE_RE = re.compile(r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>")  # finds script and style blocks
HTML_TAG_RE = re.compile(  # finds HTML tags and comments
    rf"(?i)</?(?:{HTML_TAGS})\b[^<>]*>|<!DOCTYPE[^>]*>|<!--.*?-->", re.S)
ENTITY_RE = re.compile(r"&(?:[a-zA-Z]{2,8}|#\d{2,6}|#x[0-9a-fA-F]{2,5});")  # finds HTML codes such as &amp;
MOJIBAKE = {  # broken characters -> correct ones
    "â€™": "’", "â€˜": "‘", "â€œ": "“", "â€\x9d": "”", "â€“": "–", "â€”": "—", "â€¦": "…",
    "â€¢": "•"}
STRAY_A_RE = re.compile(r"Â(?=[ -¿ ])")  # finds a broken "Â" before a symbol or space
INVISIBLE_RE = re.compile(r"[​-‏⁠-⁤﻿­]")  # finds characters that cannot be seen
SPACE_RE = re.compile(r"[^\S\n]+")  # finds spaces, but not line breaks
URL_RE = re.compile(r"\[?(?:https?://|www\.)[^\s\])>]+\]?", re.I)  # finds links
LINKEDIN_TAG_RE = re.compile(r"#LI-[A-Za-z0-9]+\b")  # finds LinkedIn tags such as #LI-Remote


def clean_text(text, drop_urls=True):
    """Usage: Remove HTML, broken characters and extra spaces. Case, punctuation and line breaks are
    kept.
    Input: text, drop_urls (True = remove links).
    Output: the clean text.
    """
    if not text:
        return ""
    text = SCRIPT_STYLE_RE.sub(" ", text)
    text = HTML_TAG_RE.sub("\n", text)
    if ENTITY_RE.search(text):
        text = html.unescape(text)
    for bad, good in MOJIBAKE.items():
        text = text.replace(bad, good)
    text = STRAY_A_RE.sub("", text).replace("�", " ")
    text = unicodedata.normalize("NFKC", text)
    text = INVISIBLE_RE.sub("", text)
    text = LINKEDIN_TAG_RE.sub(" ", text)
    if drop_urls:
        text = URL_RE.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_line(text):
    """Usage: Clean a field that should be one line, such as a title.
    Input: text.
    Output: the clean text on one line.
    """
    return SPACE_RE.sub(" ", clean_text(text, drop_urls=False).replace("\n", " ")).strip()


# --- J3: language ---------------------------------------------------------------------------

STOPWORDS = {  # common words that are typical for each language
    "en": "the and of to with you we our will your are that this for is be have from who what an at by or it can",
    "es": "el los las del con para una por nuestro nuestra como más sus está y lo al también experiencia trabajo equipo",
    "pt": "os das dos com uma você nosso nossa não são mais pelo pela também experiência trabalho equipe é em",
    "fr": "les des du une avec pour nous vous est dans sur sont notre votre et au aux être plus",
    "de": "der die und das mit für wir sie ist ein eine den dem nicht auf bei unser unsere oder zu",
    "nl": "het een van met voor wij je jij zijn bij ons onze naar ook niet wat dat",
    "it": "il gli della delle per sono che nel nella noi ed anche nostro nostra",
}
STOPWORDS = {lang: set(words.split()) for lang, words in STOPWORDS.items()}  # the same words as sets, for fast lookup
WORD_RE = re.compile(r"[a-zà-öø-ÿ]+")  # finds words
MIN_WORDS_FOR_DENSITY = 50  # words needed before the English share is checked
MIN_ENGLISH_DENSITY = 0.04  # lowest share of English words in an English text
LATIN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ɏ]")  # finds Latin letters
NON_LATIN_RE = re.compile(  # finds letters of other scripts, such as Chinese
    r"[Ͱ-ϿЀ-ӿ֐-׿؀-ۿऀ-ॿ฀-๿"
    r"぀-ヿ㐀-鿿가-힯]")


def guess_language(text, max_chars=20000):
    """Usage: Guess the language by counting common words.
    Input: text, max_chars (only this much is read).
    Output: (language, details); language is a code from STOPWORDS, "non_latin", "other_latin" or
    "unknown".
    """
    sample = (text or "")[:max_chars]
    latin, other = len(LATIN_RE.findall(sample)), len(NON_LATIN_RE.findall(sample))
    if latin + other and other / (latin + other) > 0.3:
        return "non_latin", {"non_latin_share": round(other / (latin + other), 3)}
    hits = dict.fromkeys(STOPWORDS, 0)
    words = WORD_RE.findall(sample.lower())
    n_words = len(words)
    for word in words:
        for lang, words in STOPWORDS.items():
            if word in words:
                hits[lang] += 1
    total = sum(hits.values())
    if total < 5 and n_words < MIN_WORDS_FOR_DENSITY:
        return "unknown", hits
    # Normal English has about 20% listed words, so a long text under 4% is not English.
    if n_words >= MIN_WORDS_FOR_DENSITY and hits["en"] / n_words < MIN_ENGLISH_DENSITY:
        best = max(hits, key=hits.get)
        return (best if best != "en" and hits[best] / n_words >= MIN_ENGLISH_DENSITY else "other_latin"), hits
    best = max(hits, key=hits.get)
    return best, hits


# --- shared keys ------------------------------------------------------------------------------

def norm_key(text):
    """Usage: Keep only letters and digits, to compare company names.
    Input: text.
    Output: the short text.
    """
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def norm_for_hash(text):
    """Usage: Make text lower case with single spaces, to find exact repeats.
    Input: text.
    Output: the changed text.
    """
    return re.sub(r"\s+", " ", (text or "").lower()).strip()
