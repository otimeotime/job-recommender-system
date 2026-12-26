"""Find skills in a text, using a short hand-written list. The website shows the skills shared by a
CV and a job. Whole words are compared, so "Java" is not found in "JavaScript".
"""
import re

# canonical name -> phrases that mean it (lowercase; tokenised the same way as the text)
SKILLS = {
    "Python": ["python"], "Java": ["java"], "JavaScript": ["javascript", "js"], "TypeScript": ["typescript"],
    "React": ["react", "react.js", "reactjs"], "Vue": ["vue", "vue.js", "vuejs"], "Angular": ["angular", "angularjs"],
    "Node.js": ["node.js", "nodejs"], "HTML/CSS": ["html", "html5", "css", "css3"], "PHP": ["php"], "Ruby": ["ruby"],
    "Go": ["golang"], "Rust": ["rust"], "C++": ["c++"], "C#": ["c#"], ".NET": [".net", "asp.net"], "Kotlin": ["kotlin"],
    "Swift": ["swift"], "Django": ["django"], "Flask": ["flask"], "FastAPI": ["fastapi"],
    "Spring": ["spring boot", "spring framework"],
    "SQL": ["sql"], "PostgreSQL": ["postgres", "postgresql"], "MySQL": ["mysql"], "MongoDB": ["mongo", "mongodb"],
    "Redis": ["redis"], "AWS": ["aws", "amazon web services"], "Azure": ["azure"], "GCP": ["gcp", "google cloud"],
    "Docker": ["docker"], "Kubernetes": ["kubernetes", "k8s"], "Terraform": ["terraform"], "Linux": ["linux"],
    "Git": ["git"], "CI/CD": ["ci/cd", "continuous integration"],
    "Pandas": ["pandas"], "NumPy": ["numpy"], "scikit-learn": ["scikit-learn", "sklearn"],
    "TensorFlow": ["tensorflow"], "PyTorch": ["pytorch"], "Machine Learning": ["machine learning"],
    "Deep Learning": ["deep learning"], "NLP": ["nlp", "natural language processing"],
    "Computer Vision": ["computer vision"], "LLM": ["llm", "llms", "large language model", "large language models"],
    "Spark": ["spark", "pyspark"], "Airflow": ["airflow"], "Kafka": ["kafka"], "Snowflake": ["snowflake"], "dbt": ["dbt"],
    "Tableau": ["tableau"], "Power BI": ["power bi", "powerbi"], "Excel": ["excel"],
    "Statistics": ["statistics", "statistical"], "A/B Testing": ["a/b test", "a/b testing", "a/b tests"],
    "Figma": ["figma"], "Photoshop": ["photoshop"], "Illustrator": ["illustrator"],
    "UX Research": ["ux research", "user research"], "SEO": ["seo"], "Google Analytics": ["google analytics"],
    "Content Marketing": ["content marketing"], "Copywriting": ["copywriting"],
    "Salesforce": ["salesforce"], "HubSpot": ["hubspot"], "CRM": ["crm"], "Negotiation": ["negotiation", "negotiating"],
    "Accounting": ["accounting"], "Financial Modeling": ["financial modeling", "financial modelling"],
    "QuickBooks": ["quickbooks"], "SAP": ["sap"], "Auditing": ["audit", "auditing"],
    "Recruiting": ["recruiting", "recruitment"], "Payroll": ["payroll"],
    "Project Management": ["project management"], "Agile": ["agile"], "Scrum": ["scrum"], "Jira": ["jira"],
    "AutoCAD": ["autocad"], "SolidWorks": ["solidworks"], "MATLAB": ["matlab"],
    "Patient Care": ["patient care"], "Nursing": ["nursing", "registered nurse"], "Teaching": ["teaching", "lesson plan"],
    "Supply Chain": ["supply chain"], "Logistics": ["logistics"], "Inventory": ["inventory"],
    "Customer Service": ["customer service"], "Leadership": ["leadership"], "Communication": ["communication skills"],
}

# a token: starts with a letter or digit (or ".net"-style dot), may hold + # . inside (c++, node.js)
_TOKEN_RE = re.compile(r"\.?[a-z0-9][a-z0-9+#.]*")
MAX_WORDS = 3  # longest skill phrase, in words


def _tokens(text):
    """Usage: Split a text into lowercase words.
    Input: text.
    Output: a list of words.
    """
    return [t.rstrip(".") for t in _TOKEN_RE.findall(text.lower())]


# skill phrase -> skill name, made from SKILLS
_PHRASES = {" ".join(_tokens(p)): name for name, phrases in SKILLS.items() for p in phrases}
assert max(len(p.split()) for p in _PHRASES) <= MAX_WORDS


def find_skills(text):
    """Usage: Find the skills named in a text.
    Input: text.
    Output: a set of skill names.
    """
    words = _tokens(text or "")
    found = set()
    for n in range(1, MAX_WORDS + 1):
        for i in range(len(words) - n + 1):
            name = _PHRASES.get(" ".join(words[i:i + n]) if n > 1 else words[i])
            if name:
                found.add(name)
    return found
