# Data Source Register

Checked on 2026-11-04. This records what each source's published rules say. It is not legal advice, and terms can change, so recheck before any new large crawl.

## Job sources

| Source | Access | Rules checked | Status |
|---|---|---|---|
| Greenhouse | Public Job Board API, no key | [API docs](https://developers.greenhouse.io/job-board.html) | Collected: 182,966 jobs |
| Lever | Public Postings API, no key | [API docs](https://github.com/lever/postings-api) | Collected: 76,404 jobs |
| Ashby | Public job board API, no key | Tested live; written terms not reviewed | Collected: 65,488 jobs |
| Adzuna | API key required | [Terms](https://developer.adzuna.com/docs/terms_of_service) | **Dropped** 2026-11-26: 1,058 ads were collected (23 of 25 allowed calls), then dropped and deleted at the project owner's decision |

**Adzuna conditions (historical; source dropped):** "Personal and academic research" is listed as permitted. Academic organisations are described under a 14-day trial rule, so the project's status needs confirming. The source must be cited as "The Adzuna API" with a link wherever its data is published, and each listing needs a linked "Adzuna" label of at least 116 x 23 pixels. Data must be removed if the agreement ends.

## CV sites

| Site | robots.txt | Terms | Decision |
|---|---|---|---|
| Enhancv | Allows all | No scraping clause found; "Commercial use of our platform is prohibited" | Collected: 1,295 pages, all with unique CV text. The CVs appear to be invented examples |
| HireItPeople | Allows all, crawl delay 10 seconds | Terms page does not cover content reuse or crawling; privacy policy has no clause on crawling or reuse in the parts checked | Collected: 800 pages, 399 with unique CV text (ignoring case and spacing). Pilot of 50 pages found no contact details or name-like first lines. May derive from real people's CVs, so the data stays private |
| Huntr | Allows all except `/cdn-cgi/` | Could not be read, by us or from the project owner's PC | **Excluded**: terms cannot be checked |
| Novoresume | Partial blocks | Bans "systematic or automated data collection" including scraping | **Excluded** |
| QwikResume | Partial blocks | Bans automated access, scrapers, and copying content | **Excluded** |
| Kickresume | Allows most | Bans copying beyond a single personal copy without written permission | **Excluded** |
| ResumeCoach | Has `Disallow: /` rules | Not reviewed | **Excluded** |
| PostJobFree | Partial blocks | Not reviewed | **Excluded**: hosts real people's CVs, which may expose contact details |
| LiveCareer | Unreachable | Not reviewed | **Excluded** |

**Reading "no clause found":** it means the terms do not address crawling. It is not permission, and the site content can still be copyrighted, so crawled CVs stay private and are used only for this non-commercial course project.

**Course status:** the project owner confirmed that sample CVs crawled from websites count as collected data.
