"""Lists of countries, states and cities, used to find the country of a job from its location text.
A place that is not in the lists stays unknown.
"""
import re

COUNTRIES = {  # country code -> names
    "US": "united states|united states of america|usa|us|u.s.|u.s.a.|america",
    "GB": "united kingdom|uk|u.k.|great britain|britain|england|scotland|wales|northern ireland|gb",
    "CA": "canada", "IN": "india", "DE": "germany|deutschland", "FR": "france", "ES": "spain|españa",
    "IT": "italy|italia", "NL": "netherlands|the netherlands|holland", "BE": "belgium",
    "CH": "switzerland", "AT": "austria", "IE": "ireland", "PT": "portugal", "PL": "poland",
    "SE": "sweden", "NO": "norway", "DK": "denmark", "FI": "finland", "IS": "iceland",
    "CZ": "czech republic|czechia", "SK": "slovakia", "HU": "hungary", "RO": "romania",
    "BG": "bulgaria", "GR": "greece", "HR": "croatia", "RS": "serbia", "SI": "slovenia",
    "LT": "lithuania", "LV": "latvia", "EE": "estonia", "UA": "ukraine", "BY": "belarus",
    "MD": "moldova", "GE": "georgia (country)", "AM": "armenia", "TR": "turkey|türkiye|turkiye",
    "CY": "cyprus", "MT": "malta", "LU": "luxembourg", "AL": "albania", "BA": "bosnia and herzegovina",
    "MK": "north macedonia", "ME": "montenegro", "XK": "kosovo",
    "IL": "israel", "AE": "united arab emirates|uae", "SA": "saudi arabia|ksa", "QA": "qatar",
    "KW": "kuwait", "BH": "bahrain", "OM": "oman", "JO": "jordan", "LB": "lebanon", "EG": "egypt",
    "MA": "morocco", "TN": "tunisia", "NG": "nigeria", "KE": "kenya", "GH": "ghana",
    "ZA": "south africa", "ET": "ethiopia", "UG": "uganda", "RW": "rwanda", "TZ": "tanzania",
    "SN": "senegal", "CI": "ivory coast|côte d'ivoire",
    "CN": "china|mainland china|prc", "HK": "hong kong|hong kong sar", "TW": "taiwan", "JP": "japan",
    "KR": "south korea|korea|republic of korea", "SG": "singapore", "MY": "malaysia",
    "ID": "indonesia", "TH": "thailand", "VN": "vietnam|viet nam", "PH": "philippines",
    "PK": "pakistan", "BD": "bangladesh", "LK": "sri lanka", "NP": "nepal", "KZ": "kazakhstan",
    "UZ": "uzbekistan", "AU": "australia", "NZ": "new zealand",
    "MX": "mexico|méxico", "BR": "brazil|brasil", "AR": "argentina", "CL": "chile",
    "CO": "colombia", "PE": "peru|perú", "UY": "uruguay", "PY": "paraguay", "BO": "bolivia",
    "EC": "ecuador", "VE": "venezuela", "CR": "costa rica", "PA": "panama", "GT": "guatemala",
    "SV": "el salvador", "HN": "honduras", "NI": "nicaragua", "DO": "dominican republic",
    "PR": "puerto rico", "JM": "jamaica", "TT": "trinidad and tobago", "BB": "barbados",
}

US_STATES = {  # US state code -> names
    "AL": "alabama", "AK": "alaska", "AZ": "arizona", "AR": "arkansas", "CA": "california",
    "CO": "colorado", "CT": "connecticut", "DE": "delaware", "FL": "florida", "GA": "georgia",
    "HI": "hawaii", "ID": "idaho", "IL": "illinois", "IN": "indiana", "IA": "iowa", "KS": "kansas",
    "KY": "kentucky", "LA": "louisiana", "ME": "maine", "MD": "maryland", "MA": "massachusetts",
    "MI": "michigan", "MN": "minnesota", "MS": "mississippi", "MO": "missouri", "MT": "montana",
    "NE": "nebraska", "NV": "nevada", "NH": "new hampshire", "NJ": "new jersey", "NM": "new mexico",
    "NY": "new york", "NC": "north carolina", "ND": "north dakota", "OH": "ohio", "OK": "oklahoma",
    "OR": "oregon", "PA": "pennsylvania", "RI": "rhode island", "SC": "south carolina",
    "SD": "south dakota", "TN": "tennessee", "TX": "texas", "UT": "utah", "VT": "vermont",
    "VA": "virginia", "WA": "washington", "WV": "west virginia", "WI": "wisconsin", "WY": "wyoming",
    "DC": "district of columbia|washington dc|washington d.c.|d.c.",
}
CA_PROVINCES = {  # Canadian province code -> names
    "ON": "ontario", "QC": "quebec|québec", "BC": "british columbia", "AB": "alberta",
    "MB": "manitoba", "SK": "saskatchewan", "NS": "nova scotia", "NB": "new brunswick",
    "NL": "newfoundland and labrador|newfoundland", "PE": "prince edward island",
}
AU_STATES = {  # Australian state code -> names
    "NSW": "new south wales", "VIC": "victoria", "QLD": "queensland", "WA": "western australia",
    "SA": "south australia", "TAS": "tasmania", "ACT": "australian capital territory"}

CITIES = {  # country code -> common cities
    "US": "new york|new york city|nyc|san francisco|sf|los angeles|la|chicago|boston|seattle|austin|"
          "dallas|houston|atlanta|miami|denver|washington|philadelphia|phoenix|san diego|san jose|"
          "palo alto|mountain view|menlo park|sunnyvale|redwood city|santa clara|oakland|berkeley|"
          "brooklyn|manhattan|irvine|costa mesa|hawthorne|long beach|starbase|bastrop|redmond|"
          "bellevue|portland|minneapolis|detroit|pittsburgh|nashville|charlotte|raleigh|salt lake city|"
          "las vegas|orlando|tampa|columbus|cleveland|cincinnati|indianapolis|kansas city|st. louis|"
          "baltimore|arlington|reston|mclean|chantilly|herndon|cambridge, ma|foster city|"
          "san mateo|santa monica|culver city|el segundo|sacramento|san antonio|fort worth|plano|"
          "remote us|remote - us|remote, us|remote (us)|us remote|us-remote|san francisco bay area|san francisco bay|bay area|bay",
    "GB": "london|manchester|edinburgh|glasgow|bristol|birmingham|leeds|cambridge, uk|oxford|belfast",
    "CA": "toronto|vancouver|montreal|montréal|ottawa|calgary|waterloo|edmonton",
    "DE": "berlin|munich|münchen|hamburg|frankfurt|cologne|köln|stuttgart|düsseldorf|metzingen",
    "FR": "paris|lyon|marseille|toulouse|lille|nantes|bordeaux",
    "ES": "madrid|barcelona|valencia|malaga|málaga|seville|sevilla",
    "NL": "amsterdam|rotterdam|utrecht|eindhoven|the hague",
    "IE": "dublin|cork", "PT": "lisbon|lisboa|porto", "PL": "warsaw|krakow|kraków|wroclaw|wrocław|gdansk",
    "IT": "milan|milano|rome|roma|turin|torino", "CH": "zurich|zürich|geneva|lausanne|basel",
    "SE": "stockholm|gothenburg", "DK": "copenhagen", "NO": "oslo", "FI": "helsinki",
    "AT": "vienna|wien", "BE": "brussels|antwerp", "CZ": "prague", "HU": "budapest",
    "RO": "bucharest|cluj-napoca", "LT": "vilnius", "EE": "tallinn", "UA": "kyiv|kiev|lviv",
    "GR": "athens", "TR": "istanbul|ankara", "IL": "tel aviv|tel aviv-yafo|jerusalem|haifa|herzliya",
    "AE": "dubai|abu dhabi", "SA": "riyadh|jeddah", "QA": "doha", "EG": "cairo",
    "IN": "bangalore|bengaluru|mumbai|delhi|new delhi|gurgaon|gurugram|noida|hyderabad|pune|chennai|kolkata|ahmedabad",
    "SG": "singapore", "HK": "hong kong", "JP": "tokyo|osaka|kyoto|yokohama", "KR": "seoul|busan|pangyo",
    "CN": "beijing|shanghai|shenzhen|guangzhou|hangzhou|chengdu|nanjing|tianjin|suzhou",
    "TW": "taipei|hsinchu", "PH": "manila|makati|cebu|taguig|quezon city", "MY": "kuala lumpur",
    "ID": "jakarta", "TH": "bangkok", "VN": "ho chi minh city|hanoi", "AU": "sydney|melbourne|brisbane|perth",
    "NZ": "auckland|wellington", "MX": "mexico city|cdmx|ciudad de méxico|guadalajara|monterrey",
    "BR": "são paulo|sao paulo|rio de janeiro|belo horizonte|curitiba|porto alegre|recife|florianópolis",
    "AR": "buenos aires", "CO": "bogotá|bogota|medellín|medellin", "CL": "santiago", "PE": "lima",
    "ZA": "cape town|johannesburg", "NG": "lagos", "KE": "nairobi",
}


def _table(mapping):
    """Usage: Turn code -> names into name -> code.
    Input: mapping (names separated by a vertical bar).
    Output: a dict.
    """
    table = {}
    for code, names in mapping.items():
        for name in names.split("|"):
            table[name] = code
    return table


COUNTRY_BY_NAME = _table(COUNTRIES)  # country name -> code
STATE_BY_NAME = _table(US_STATES)  # US state name -> code
PROVINCE_BY_NAME = _table(CA_PROVINCES)  # Canadian province name -> code
AU_STATE_BY_NAME = _table(AU_STATES)  # Australian state name -> code
CITY_COUNTRY = _table(CITIES)  # city -> country code
REMOTE_RE = re.compile(  # finds words that mean remote work
    r"\bremote\b|\banywhere\b|\bwork from home\b|\bwfh\b|\bdistributed\b|\btelecommute", re.I)
HYBRID_RE = re.compile(r"\bhybrid\b", re.I)  # finds the word "hybrid"
OFFICE_WORDS_RE = re.compile(  # finds words such as "office", removed before the search
    r"\b(office|offices|hq|headquarters|metro area|metropolitan area|area|campus)\b", re.I)
PARTS_RE = re.compile(r"\s*[,;/|()\-–—•]\s*|\s+or\s+")  # splits a location into parts


def country_from_text(text):
    """Usage: Find the country in a location text.
    Input: text (such as "Austin, TX").
    Output: (country code, region code); "" if not found.
    """
    if not text:
        return "", ""
    text = OFFICE_WORDS_RE.sub(" ", text).strip()
    lowered = text.lower()
    if lowered in CITY_COUNTRY:
        return CITY_COUNTRY[lowered], ""
    parts = [p for p in PARTS_RE.split(lowered) if p]
    raw_parts = [p for p in PARTS_RE.split(text.strip()) if p]
    # look from the end ("Austin, Texas, United States"), countries first, then states and cities
    for part in reversed(parts):
        if part in COUNTRY_BY_NAME:
            region = ""
            for p in parts:
                if p in STATE_BY_NAME and COUNTRY_BY_NAME[part] == "US":
                    region = STATE_BY_NAME[p]
            return COUNTRY_BY_NAME[part], region
    for part, raw in zip(reversed(parts), reversed(raw_parts)):
        # two-letter state codes only count when written in capitals ("Austin, TX")
        if part in STATE_BY_NAME and (len(part) > 2 or raw.isupper()):
            return "US", STATE_BY_NAME[part]
        if raw.upper() in US_STATES and len(raw) == 2 and raw.isupper():
            return "US", raw.upper()
        if part in PROVINCE_BY_NAME or (raw.upper() in CA_PROVINCES and raw.isupper() and len(raw) == 2):
            return "CA", PROVINCE_BY_NAME.get(part, raw.upper())
        # other two-letter country codes ("Berlin, DE" is Delaware's code too, so states win)
        if len(raw) == 2 and raw.isupper() and raw in COUNTRIES:
            return raw, ""
        if part in AU_STATE_BY_NAME or (raw.upper() in AU_STATES and raw.isupper() and len(raw) == 3):
            return "AU", AU_STATE_BY_NAME.get(part, raw.upper())
    for part in parts:
        if part in CITY_COUNTRY:
            return CITY_COUNTRY[part], ""
    # last try: single words ("Remote Canada", "Cambridge, MA USA", "US > Arizona > Phoenix")
    words = re.findall(r"[A-Za-z.]+", text)
    for word in words:
        if word.lower() in COUNTRY_BY_NAME and (len(word) > 2 or word.isupper()):
            return COUNTRY_BY_NAME[word.lower()], ""
    for word in words:
        if len(word) == 2 and word.isupper() and word in US_STATES:
            return "US", word
    return "", ""
