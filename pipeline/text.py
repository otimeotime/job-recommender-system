"""Text helpers shared by the job and CV preprocessing stages.

Everything here is rule-based and has no trained model, so each rule can be read and
explained. The functions are pure (text in, text out) so they can be unit tested.
"""
import html
import re
import unicodedata

# --- J2 / C1: clean text -------------------------------------------------------------------

# Real HTML tag names only. Placeholders written in angle brackets, such as <Python>,
# <TBD> or <Your Name>, are words in the posting and are kept.
HTML_TAGS = (
    "a|abbr|article|aside|b|big|blockquote|body|br|button|center|code|col|colgroup|dd|del|div|dl|"
    "dt|em|figcaption|figure|font|footer|form|h[1-6]|head|header|hr|html|i|iframe|img|input|ins|"
    "label|li|link|meta|nav|ol|p|path|pre|s|section|small|span|strike|strong|sub|sup|svg|table|"
    "tbody|td|tfoot|th|thead|title|tr|tt|u|ul"
)
SCRIPT_STYLE_RE = re.compile(r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>")
HTML_TAG_RE = re.compile(rf"(?i)</?(?:{HTML_TAGS})\b[^<>]*>|<!DOCTYPE[^>]*>|<!--.*?-->", re.S)
ENTITY_RE = re.compile(r"&(?:[a-zA-Z]{2,8}|#\d{2,6}|#x[0-9a-fA-F]{2,5});")
# UTF-8 text that was decoded as Windows-1252 once ("Â®" for "®", "â€™" for "’").
MOJIBAKE = {"â€™": "’", "â€˜": "‘", "â€œ": "“", "â€\x9d": "”", "â€“": "–", "â€”": "—", "â€¦": "…",
            "â€¢": "•"}
STRAY_A_RE = re.compile(r"Â(?=[ -¿ ])")
INVISIBLE_RE = re.compile(r"[​-‏⁠-⁤﻿­]")
SPACE_RE = re.compile(r"[^\S\n]+")           # any whitespace except a line break
URL_RE = re.compile(r"\[?(?:https?://|www\.)[^\s\])>]+\]?", re.I)
LINKEDIN_TAG_RE = re.compile(r"#LI-[A-Za-z0-9]+\b")


def clean_text(text, drop_urls=True):
    """Return text with markup, broken characters and messy whitespace fixed.

    Keeps case, punctuation and line breaks, so tokens such as C++, C#, .NET and Node.js
    survive and later steps can still see paragraphs and bullet lists.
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
    """Clean a one-line field such as a title or a department."""
    return SPACE_RE.sub(" ", clean_text(text, drop_urls=False).replace("\n", " ")).strip()


# --- J3: language ---------------------------------------------------------------------------

# Short lists of very common words that are typical for each language. A text is assigned
# to the language whose words it uses most. Words common to several languages ("de", "en",
# "a", "la") are left out so they do not decide the vote.
STOPWORDS = {
    "en": "the and of to with you we our will your are that this for is be have from who what an at by or it can",
    "es": "el los las del con para una por nuestro nuestra como más sus está y lo al también experiencia trabajo equipo",
    "pt": "os das dos com uma você nosso nossa não são mais pelo pela também experiência trabalho equipe é em",
    "fr": "les des du une avec pour nous vous est dans sur sont notre votre et au aux être plus",
    "de": "der die und das mit für wir sie ist ein eine den dem nicht auf bei unser unsere oder zu",
    "nl": "het een van met voor wij je jij zijn bij ons onze naar ook niet wat dat",
    "it": "il gli della delle per sono che nel nella noi ed anche nostro nostra",
}
STOPWORDS = {lang: set(words.split()) for lang, words in STOPWORDS.items()}
WORD_RE = re.compile(r"[a-zà-öø-ÿ]+")
MIN_WORDS_FOR_DENSITY = 50
MIN_ENGLISH_DENSITY = 0.04
LATIN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ɏ]")
NON_LATIN_RE = re.compile(
    r"[Ͱ-ϿЀ-ӿ֐-׿؀-ۿऀ-ॿ฀-๿"
    r"぀-ヿ㐀-鿿가-힯]")


def guess_language(text, max_chars=20000):
    """Return (language, details) for a text.

    language is a code from STOPWORDS; "non_latin" when more than 30% of the letters are from
    another script (Chinese, Japanese, Korean, Cyrillic, Arabic, ...); "other_latin" for a long
    text (50+ words) where fewer than 4% of the words are English list words and no other listed
    language reaches that share; or "unknown" for a short text with fewer than 5 listed words.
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
    # Languages without a word list here (Polish, Hungarian, Danish, ...) give few hits for every
    # list. English job text has roughly one listed word in five, so a long text with fewer
    # than one in 25 is not English.
    if n_words >= MIN_WORDS_FOR_DENSITY and hits["en"] / n_words < MIN_ENGLISH_DENSITY:
        best = max(hits, key=hits.get)
        return (best if best != "en" and hits[best] / n_words >= MIN_ENGLISH_DENSITY else "other_latin"), hits
    best = max(hits, key=hits.get)
    return best, hits


# --- shared keys ------------------------------------------------------------------------------

def norm_key(text):
    """Lowercase letters and digits only: 'Scale AI, Inc.' and 'scaleai' compare equal."""
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def norm_for_hash(text):
    """Lowercase, single-spaced text used to find exact duplicates."""
    return re.sub(r"\s+", " ", (text or "").lower()).strip()
