"""Fill the web database with made-up jobs, so the website can run without the real data.
Run it with `python -m api.seed_demo`. The website shows a banner while demo jobs are present, and
api/load_jobs.py removes them.
"""
import argparse
import random
from datetime import datetime, timedelta, timezone

from sqlalchemy import delete, func, select

from api import dw
from api.db import Job, SessionLocal, init_db

# family -> (titles, skills typical for the family)
FAMILIES = {
    "Software & IT": (["Software Engineer", "Backend Engineer", "Frontend Developer", "Full Stack Developer",
                       "DevOps Engineer", "Site Reliability Engineer", "Mobile Developer", "QA Engineer"],
                      ["Python", "Java", "JavaScript", "TypeScript", "React", "Vue", "Node.js", "Go (golang)", "Docker",
                       "Kubernetes", "AWS", "PostgreSQL", "Git", "CI/CD", "Linux", "C#", ".NET", "Kotlin", "Swift"]),
    "Data & AI": (["Data Scientist", "Data Engineer", "Data Analyst", "Machine Learning Engineer",
                   "Analytics Engineer", "AI Engineer", "Business Intelligence Analyst"],
                  ["Python", "SQL", "Pandas", "NumPy", "scikit-learn", "PyTorch", "TensorFlow", "Spark", "Airflow",
                   "dbt", "Snowflake", "Tableau", "Power BI", "statistics", "machine learning", "deep learning", "NLP", "LLMs"]),
    "Engineering (non-software)": (["Mechanical Engineer", "Electrical Engineer", "Civil Engineer", "Aerospace Engineer"],
                                   ["AutoCAD", "SolidWorks", "MATLAB", "project management", "Excel"]),
    "Product & Project Management": (["Product Manager", "Project Manager", "Technical Program Manager", "Product Owner"],
                                     ["Agile", "Scrum", "Jira", "A/B testing", "SQL", "project management", "communication skills"]),
    "Design & Creative": (["Product Designer", "UX Designer", "Graphic Designer", "UI Designer"],
                          ["Figma", "Photoshop", "Illustrator", "user research", "HTML", "CSS"]),
    "Marketing & Communications": (["Marketing Manager", "Content Marketing Specialist", "SEO Specialist", "Growth Marketer"],
                                   ["SEO", "Google Analytics", "content marketing", "copywriting", "HubSpot", "A/B testing", "Excel"]),
    "Sales & Business Development": (["Account Executive", "Sales Development Representative", "Business Development Manager"],
                                     ["Salesforce", "CRM", "negotiation", "HubSpot", "communication skills"]),
    "Customer Service & Success": (["Customer Success Manager", "Customer Support Specialist", "Technical Support Engineer"],
                                   ["customer service", "CRM", "Salesforce", "communication skills", "Jira"]),
    "Finance & Accounting": (["Financial Analyst", "Accountant", "Senior Accountant", "FP&A Analyst"],
                             ["accounting", "Excel", "financial modeling", "QuickBooks", "SAP", "auditing", "SQL"]),
    "HR & Recruiting": (["Technical Recruiter", "HR Business Partner", "Talent Acquisition Specialist"],
                        ["recruiting", "payroll", "communication skills", "Excel"]),
    "Legal & Compliance": (["Corporate Counsel", "Compliance Analyst", "Paralegal"], ["auditing", "Excel", "communication skills"]),
    "Healthcare": (["Registered Nurse", "Physician Assistant", "Medical Assistant"], ["patient care", "nursing", "communication skills"]),
    "Education & Training": (["Teacher", "Instructional Designer", "Corporate Trainer"], ["teaching", "lesson plan", "communication skills"]),
    "Operations & Supply Chain": (["Operations Manager", "Supply Chain Analyst", "Logistics Coordinator"],
                                  ["supply chain", "logistics", "inventory", "Excel", "SQL", "SAP"]),
    "Trades, Manufacturing & Construction": (["Electrician", "Maintenance Technician", "Construction Superintendent"],
                                             ["AutoCAD", "inventory", "leadership"]),
    "Hospitality, Retail & Food Service": (["Store Manager", "Barista", "Line Cook", "Retail Associate"],
                                           ["customer service", "inventory", "leadership"]),
    "Administrative & Office": (["Executive Assistant", "Office Manager", "Administrative Assistant"],
                                ["Excel", "communication skills", "project management"]),
    "Executive & Strategy": (["Director of Engineering", "Head of Strategy", "VP of Operations"],
                             ["leadership", "strategy", "financial modeling", "communication skills"]),
    "Science & Research": (["Research Scientist", "Lab Technician", "Biostatistician"], ["statistics", "Python", "MATLAB"]),
}
# made-up company names
COMPANIES = ["Northwind Labs", "Bluepeak Analytics", "Cedar & Co", "Orbitly", "Lumen Health", "Quartzline",
             "Harbor Logistics", "Pinecrest Foods", "Vantage Robotics", "Meridian Finance", "Atlas Learning",
             "Brightpath Retail", "Silverfin AI", "Copperleaf Energy", "Redwood Legal", "Nimbus Cloud",
             "Kestrel Aerospace", "Juniper Care", "Tidewater Construction", "Polaris Media"]
# (country, region, location text) of the jobs
PLACES = [("US", "CA", "San Francisco, CA"), ("US", "NY", "New York, NY"), ("US", "TX", "Austin, TX"),
          ("US", "WA", "Seattle, WA"), ("CA", "ON", "Toronto, ON"), ("GB", "", "London, United Kingdom"),
          ("DE", "", "Berlin, Germany"), ("SG", "", "Singapore"), ("VN", "", "Ho Chi Minh City, Vietnam"),
          ("AU", "NSW", "Sydney, NSW"), ("", "", "Remote")]
# country -> currency of its salaries
CURRENCY = {"US": "USD", "CA": "CAD", "GB": "GBP", "DE": "EUR", "SG": "SGD", "AU": "AUD"}
# words put before a title; "" is listed twice to be more common
LEVELS = ["", "", "Senior ", "Junior ", "Lead ", "Staff "]


def make_job(i, rng, now):
    """Usage: Make one demo job.
    Input: i (number of the job), rng (random generator), now (current time).
    Output: a Job.
    """
    family = rng.choice(list(FAMILIES)) if rng.random() > 0.04 else ""
    titles, skills = FAMILIES[family or "Administrative & Office"]
    title = rng.choice(LEVELS) + rng.choice(titles)
    company = rng.choice(COMPANIES)
    country, region, location = rng.choice(PLACES)
    workplace = "remote" if location == "Remote" else rng.choice(["onsite", "hybrid", "remote", "unknown"])
    employment = rng.choices(["full_time", "part_time", "contract", "internship", "unknown"], [70, 6, 8, 4, 12])[0]
    if title.startswith("Junior ") and rng.random() < 0.3:
        employment = "internship"
    picked = rng.sample(skills, k=min(len(skills), rng.randint(3, 6)))
    description = (
        f"About {company}\n{company} is a fictional company used for demo data. We are growing our "
        f"{family or 'operations'} team.\n\nWhat you will do\n"
        f"- Work as a {title} with a friendly, cross-functional team.\n"
        f"- Use {', '.join(picked[:3])} every day to deliver results.\n- Share knowledge and improve how we work.\n\n"
        f"What you bring\n" + "\n".join(f"- Experience with {s}" for s in picked) +
        "\n- Clear written and spoken English.\n\nThis posting is demo data, not a real job."
    )
    salary_min = salary_max = None
    if country in CURRENCY and rng.random() < 0.55:
        base = rng.randrange(40_000, 180_000, 5_000)
        salary_min, salary_max = float(base), float(base + rng.randrange(10_000, 60_000, 5_000))
    return Job(
        job_id=f"demo:{i}", source="demo", company_key="demo-" + company.lower().replace(" & ", "-").replace(" ", "-"),
        company_name=company, title=title, description=description, family=family,
        department_raw=family.split(" &")[0] if family else "", location_raw=location, locations=[location],
        country=country, region=region, workplace_type=workplace, employment_type=employment,
        salary_min_year=salary_min, salary_max_year=salary_max,
        salary_currency=CURRENCY.get(country, "") if salary_max else "",
        posted_at=now - timedelta(days=rng.randint(0, 400), hours=rng.randint(0, 23)),
        n_postings=rng.choices([1, 2, 3, 8], [85, 8, 5, 2])[0], url=f"https://example.com/jobs/demo-{i}",
        is_active=rng.random() > 0.03,
    )


def main(argv=None):
    """Usage: Replace the demo jobs in the database.
    Input: argv (command line words, default the real ones).
    Output: none.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--if-empty", action="store_true", help="do nothing when the jobs table has rows")
    args = parser.parse_args(argv)

    init_db()
    rng = random.Random(args.seed)
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    with SessionLocal() as session:
        if args.if_empty and session.scalar(select(func.count()).select_from(Job)):
            print("Jobs table is not empty; no demo jobs added")
            return
        session.execute(delete(Job).where(Job.source == "demo"))
        session.add_all(make_job(i, rng, now) for i in range(args.n))
        session.commit()
    dw.rebuild()
    print(f"Added {args.n} demo jobs")


if __name__ == "__main__":
    main()
