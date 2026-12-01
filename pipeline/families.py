"""Job family rules: map a job title (or a CV's target title) to one shared list of fields.

The same rules label jobs (stage J6) and CVs (stage C4), so a CV and a job can be compared by
field in the evaluation. Rules are keyword patterns checked in order; the first that matches
wins, so more specific patterns ("data engineer") come before general ones ("engineer").
Anything no rule matches stays unlabelled ("").

The list of families is provisional (docs/preprocessing_report.md explains it). Changing it
means editing FAMILIES and RULES and rerunning stages J6 and C4 only.
"""
import re

FAMILIES = [
    "Software & IT", "Data & AI", "Engineering (non-software)", "Product & Project Management",
    "Design & Creative", "Marketing & Communications", "Sales & Business Development",
    "Customer Service & Success", "Finance & Accounting", "HR & Recruiting", "Legal & Compliance",
    "Healthcare", "Education & Training", "Operations & Supply Chain",
    "Trades, Manufacturing & Construction", "Hospitality, Retail & Food Service",
    "Administrative & Office", "Executive & Strategy", "Science & Research",
]

# (family, pattern). Order matters: the first matching rule decides.
RULES = [
    # very specific phrases that would otherwise be caught by a broader rule below
    ("Administrative & Office", r"executive assistant|administrative assistant|personal assistant"),
    ("Software & IT", r"\bit support|desktop support|help ?desk|service desk|\bit technician"),
    ("Sales & Business Development", r"sales engineer|solutions? (engineer|consultant)|pre-?sales|account executive|"
                                     r"business development|\bbdr\b|\bsdr\b|account manager|sales(?!force)|\bsale\b|real estate (agent|broker)|realtor|estate agent|relationship manager|lead generation|wholesale"),
    ("Customer Service & Success", r"customer (success|service|support|care|experience)|client (success|service|services)|"
                                   r"support (specialist|agent|representative|associate)|call cent|contact cent|help ?desk agent|"
                                   r"technical support|guest services"),
    ("Data & AI", r"data (scien|engineer|analy|architect|platform|infrastructure|governance|quality|warehouse|"
                  r"specialist|manager|lead|annotat|labell?|operations|steward|modell?er|visuali)|machine learning|"
                  r"\bml\b|deep learning|\bnlp\b|computer vision|ai (engineer|scientist|researcher|research)|"
                  r"analytics|business intelligence|\bbi\b (developer|analyst|engineer)|statistic|quantitative|"
                  r"\bquant\b|applied scientist|\betl\b|database (developer|administrator)|\bdba\b|"
                  r"\bsql\b|\bsas\b|informatica|research engineer|\bdata\b(?! entry| center| centre| collector)"),
    ("Engineering (non-software)", r"\basic\b|\bfpga\b|chip design|silicon|pcb design|"
                                   r"\b(mechanical|electrical|structural|civil|chemical|aerospace)\b.*\bengineer"),
    ("Software & IT", r"software|developer|programmer|full[- ]?stack|front[- ]?end|back[- ]?end|web dev|"
                      r"\bios\b|android|mobile (engineer|developer)|devops|\bsre\b|site reliability|platform engineer|"
                      r"infrastructure engineer|cloud|security engineer|cyber|vulnerability|information security|infosec|"
                      r"penetration|network (engineer|admin|administrator|architect)|system(s)? admin|sysadmin|"
                      r"\bit\b|information technology|help ?desk|desktop support|tech support|technical lead|"
                      r"\bqa\b|quality assurance|\bsdet\b|test automation|\btester\b|test manager|security analyst|ethical hacker|service desk|application support|release manager|incident manager|problem manager|configuration manager|system analyst|kubernetes|microservices|mongodb|\baws\b|technology manager|technical manager|database manager|automation engineer|solutions architect|"
                      r"enterprise architect|\barchitect\b.*\b(software|cloud|technical|systems|it)\b|"
                      r"\bsap\b|salesforce|servicenow|peoplesoft|sharepoint|mainframe|websphere|oracle|\.net|java|python|"
                      r"golang|ruby|php|\breact\b|forward[- ]deployed|founding engineer|product engineer|staff engineer|embedded software|firmware|game (developer|programmer|engineer)|"
                      r"engineering manager|member of technical staff|\bmts\b|tech lead|scrum master|"
                      r"\bengineer\b.*\b(backend|frontend|product|platform|infrastructure|systems|reliability|tools)\b"),
    ("Product & Project Management", r"product (manager|owner|lead|management|operations|director|head|vp|analyst|specialist|development)|project (analyst|controls)|implementation manager|proposal manager|bid manager|engagement manager|solution manager|"
                                     r"\bhead of product\b|program manager|project (manager|management|coordinator|lead|director)|"
                                     r"\bpmo\b|delivery manager|business analyst|business systems analyst|technical program"),
    ("Design & Creative", r"(?<!asic )design(er)?\b|\bux\b|\bactor\b|musician|\bdj\b|dance|performing arts|film|concept art|\bmodel\b|theatre|theater|stage manager|\bui\b|user experience|user research|illustrat|animat|art director|"
                          r"creative|video|photograph|\bmotion\b|3d (artist|model)|artist|editor|writer|copywrit|"
                          r"content (creator|producer|designer)|producer|cinemat|game design|graphic|visual(?! merchandis)|fashion|"
                          r"interior|architect(ural)?\b|translator|interpreter|technical writer|journalist|reporter"),
    ("Marketing & Communications", r"marketing|\bppc\b|crm manager|media manager|communication manager|podcast|brand|growth|seo|\bsem\b|social media|content|communications|"
                                   r"public relations|\bpr\b|campaign|community manager|media (buyer|planner)|"
                                   r"advertis|demand gen|lifecycle|e-?commerce|influencer|events?\b"),
    ("Finance & Accounting", r"account(ant|ing)|finance|financial|\bbank|teller|(?<!freight )broker|\bcpa\b|private equity|asset manager|revenue|pricing|appraiser|controller|treasur|\btax\b|audit|payroll|"
                             r"bookkeep|accounts (payable|receivable)|billing|credit|underwrit|actuar|invest|"
                             r"\bfp&a\b|banker|banking|trader|trading|portfolio|wealth|insurance|claims|loan|mortgage|"
                             r"collections|procurement analyst|cfo"),
    ("HR & Recruiting", r"recruit|talent acquisition|talent manager|staffing manager|people manager|diversity|sourcer|human resources|\bhr\b|people (partner|operations|ops|team)|"
                        r"\bhrbp\b|compensation|benefits|payroll|learning and development|\bl&d\b|workforce|employee"),
    ("Legal & Compliance", r"legal|lawyer|attorney|\bcounsel\b|paralegal|compliance|regulatory|privacy|contracts? manager|"
                           r"\bkyc\b|\baml\b|risk (analyst|manager|officer)|governance|ethics|notary|solicitor|clerk of"),
    ("Healthcare", r"nurse|nursing|\brn\b|\blpn\b|\bcna\b|physician|doctor|medical|clinical|clinic|patient|"
                   r"therap(ist|y)|pharmac|dental|dentist|hygienist|veterinar|\bvet\b|psycholog|psychiatr|counsel(l)?or|"
                   r"behavior(al)? tech|\baba\b|\brbt\b|\bbcba\b|caregiver|home health|hospice|health(?!\s*(&|and)\s*safety)|surgeon|"
                   r"radiolog|sonograph|phlebotom|\bemt\b|paramedic|optomet|audiolog|dietitian|nutrition|midwife|"
                   r"care (assistant|worker|coordinator)|social worker|chiropract|speech|ophthalm|cardiolog|dermatolog|oncolog|neurolog|urolog|gastroenterolog|an(a)?esthes|p(a)?ediatric|obstetric|gyn(a)?ecolog|orthop(a)?ed|physiotherap|\blvn\b|dietician|surgical tech|care manager|case manager|practice manager"),
    ("Education & Training", r"teacher|teaching|tutor|librar|archivist|mentor|instructor|professor|lecturer|educat|school|curriculum|"
                             r"trainer|training|coach|faculty|academic|paraprofessional|teaching assistant|"
                             r"learning (designer|specialist)|admissions|student"),
    ("Data & AI", r"\bai\b|artificial intelligence|\bllm\b|agentic"),
    ("Engineering (non-software)", r"mechanical|electrical|civil|structural|chemical|aerospace|avionics|propulsion|"
                                   r"hardware|manufacturing engineer|process engineer|industrial engineer|"
                                   r"quality engineer|reliability engineer|test engineer|validation engineer|"
                                   r"systems engineer|\brf\b|antenna|optical|photonic|semiconductor|asic|fpga|"
                                   r"pcb|analog|power (electronics|systems)|robotics|controls engineer|mechatronic|"
                                   r"environmental engineer|geotechnical|materials engineer|design engineer|"
                                   r"\bengineer\b|\bengineering\b"),
    ("Science & Research", r"scientist|research(er)?\b|laborator|\blab\b|biolog|chemist|physicist|geolog|"
                           r"biotech|genomic|immunolog|microbiolog|postdoc|r&d"),
    ("Operations & Supply Chain", r"operations|logistic|supply chain|plant manager|factory manager|production manager|quality (manager|specialist|supervisor)|category manager|sourcing|commodity|vendor manager|packaging|demand planning|import|export|parts manager|stock manager|site manager|field (service )?manager|process manager|continuous improvement|six sigma|business continuity|property manager|real estate manager|pilot|airport|travel manager|energy manager|environmental manager|freight|warehouse|fulfil?ment|inventory|procurement|"
                                  r"purchas|buyer|planner|scheduler|dispatch|fleet|shipping|distribution|"
                                  r"driver|courier|delivery|transport|facilit|business operations|\bops\b|"
                                  r"security (officer|guard)|safety|\behs\b|quality (control|inspector|technician)|"
                                  r"data collector|field (agent|operations)"),
    ("Trades, Manufacturing & Construction", r"technician|mechanic|electrician|handyman|landscap|pest control|factory worker|plumb|hvac|welder|machinist|"
                                             r"carpent|construction|superintendent|foreman|installer|assembl|"
                                             r"production (worker|associate|operator|technician)|operator|"
                                             r"manufactur|maintenance|craftsman|laborer|painter|roofer|"
                                             r"\bcnc\b|fabricat|tool and die|lineman|apprentice"),
    ("Hospitality, Retail & Food Service", r"retail|store|cashier|waiter|waitress|banquet|bar manager|catering|culinary|casino|club manager|guest relations|venue|tour guide|flight attendant|lifeguard|nanny|babysit|child ?care|esthetician|budtender|porter|\bwine\b|barista|server|bartender|\bchef\b|\bcook\b|kitchen|"
                                           r"restaurant|hospitality|hotel|housekeep|front desk|host(ess)?\b|"
                                           r"food|dishwasher|merchandis|stylist|sales associate|\bshop\b|crew member|"
                                           r"team member|key ?holder|beauty|\bspa\b|massage|fitness|gym|piercer|"
                                           r"tattoo|cleaner|janitor|custodian|concierge|valet|ticket|usher"),
    ("Administrative & Office", r"assistant|administrat|records manager|knowledge manager|receptionist|secretar|office (manager|coordinator|assistant)|"
                                r"clerk|data entry|coordinator|executive assistant|scheduler|virtual assistant|"
                                r"chief of staff|operations associate"),
    ("Executive & Strategy", r"\bceo\b|\bcoo\b|business owner|\bexecutive\b|department head|\bcto\b|\bcmo\b|\bcro\b|chief|president|founder|general manager|"
                             r"managing director|strategy|strategic|consultant|consulting|business analyst|"
                             r"principal\b|director|head of"),
]
RULES = [(family, re.compile(pattern, re.I)) for family, pattern in RULES]

assert all(family in FAMILIES for family, _ in RULES)


def family_of(title):
    """Return (family, matched_text) for a title, or ("", "") when no rule matches."""
    title = title or ""
    for family, pattern in RULES:
        m = pattern.search(title)
        if m:
            return family, m.group(0)
    return "", ""
