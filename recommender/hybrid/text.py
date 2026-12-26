"""Text rules used by the model: the tokenizer, boilerplate removal and CV placeholders.

Boilerplate (equal-opportunity statements, privacy notices, visa and background-check lines) repeats
across thousands of postings and says nothing about the job itself. The preprocessing report left its
removal to the model (docs/preprocessing_report.md, section 8), so lines that match it are dropped here,
before words are counted.
"""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# A token starts with a letter and may contain + # . inside, so C++, C#, Node.js and S3 survive.
# Tokens that start with a digit ("5+", "2026") are dropped.
TOKEN_PATTERN = r"(?u)\b[^\W\d_][\w+#.]*[\w+#]"
TOKEN = re.compile(TOKEN_PATTERN)

BOILERPLATE = re.compile(
    r"equal (employment )?opportunit|without regard to|regardless of (race|age|gender|sex)"
    r"|race, (color|colour|creed|religion)|protected veteran|sexual orientation|gender identity"
    r"|reasonable accommodation|e-verify|affirmative action|eeoc|know your rights"
    r"|privacy (notice|policy|statement)|personal (data|information) (we|will|is|are)"
    r"|pay transparency|fair chance|criminal histor|arrest (and|or) conviction|background check"
    r"|visa sponsorship|recruit(ment|ing) agenc|unsolicited (resume|cv)|third.party recruiters",
    re.I)

CV_PLACEHOLDER = re.compile(r"\[(?:EMAIL|PHONE|URL)\]")

# Seniority from a job title. First match wins, so "Senior Director" is executive and "Lead Intern" is intern.
LEVELS = [("executive", r"\b(head of|director|vp|vice president|chief|cto|ceo|cfo|coo|cmo)\b"),
          ("intern", r"\b(intern|internship|trainee|apprentice)\b"),
          ("lead", r"\b(lead|principal)\b"),
          ("senior", r"\b(senior|sr)\b"),
          ("junior", r"\b(junior|jr|entry.level|graduate)\b")]
LEVEL_RULES = [(name, re.compile(rule, re.I)) for name, rule in LEVELS]
# Order on one scale; "mid" is a CV with 3-4 years, which job titles rarely state.
LEVEL_RANK = {"intern": 0, "junior": 1, "mid": 2, "senior": 3, "lead": 4, "executive": 5}
NUMBER_WORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"]
YEARS = re.compile(r"\b(\d{1,2}|" + "|".join(NUMBER_WORDS) + r")\+?\s*(?:years?|yrs?)\b", re.I)
# A student or new graduate: an intern role near the top, or phrases such as "social work student with".
# Plain "student" is left out: teachers' CVs use it all the time ("student engagement").
STUDENT = re.compile(
    r"\b(intern|internship|student (?:with|at|in|of|seeking|looking|pursuing)|(?:final|third|fourth).year"
    r"|undergraduate student|(?:a|as an?) fresher|new grad(?:uate)?|recent(?:ly)? graduated?"
    r"|expected (?:graduation )?(?:in )?(?:\w+ )?20\d\d|gpa)\b", re.I)
SEEKS_INTERNSHIP = re.compile(r"\b(seeking|looking for|applying for)\b[^.\n]{0,40}\binternship", re.I)
# Someone moving to a new field. "Transitioning" alone is too loose ("transitioning five systems to AWS").
CAREER_CHANGE = re.compile(r"\b(transitioning (?:from|into|to)|career change|changing careers|switching careers"
                           r"|career switch)\b", re.I)


def years_of(text):
    """Every "N years" in the text, as numbers ("five years" counts as 5)."""
    out = []
    for y in YEARS.findall(text):
        n = int(y) if y.isdigit() else NUMBER_WORDS.index(y.lower()) + 1
        if n <= 40:
            out.append(n)
    return out


def level(title):
    return next((name for name, rule in LEVEL_RULES if rule.search(title)), "")


def cv_level(text, head=1500):
    """A CV's seniority from its first part (usually the summary), or "" if it gives no clue.
    The CV's own title is hidden in evaluation, so the title can't be used.

    A student or new graduate with at most a year of experience is a junior, or an intern if they are looking
    for an internship. Someone changing careers is a junior in the new field, whatever their years in the old
    one. Otherwise the largest "N years" decides."""
    head = text[:head]
    years = years_of(head)
    if STUDENT.search(head) and max(years, default=0) <= 1:
        return "intern" if SEEKS_INTERNSHIP.search(head) else "junior"
    if CAREER_CHANGE.search(head):
        return "junior"
    if not years:
        return ""
    y = max(years)
    return "junior" if y <= 2 else "mid" if y <= 4 else "senior" if y <= 9 else "lead"


def strip_boilerplate(text):
    """Drop every line (paragraph) that contains a boilerplate phrase."""
    return "\n".join(line for line in text.split("\n") if not BOILERPLATE.search(line))


def clean_cv(text):
    """Remove the [EMAIL]/[PHONE]/[URL] tokens left by CV preprocessing (step C2)."""
    return CV_PLACEHOLDER.sub(" ", text)


def content_words(text):
    """Lowercased tokens without stop words, in order of appearance."""
    return [w for w in TOKEN.findall(text.lower()) if w not in ENGLISH_STOP_WORDS]
