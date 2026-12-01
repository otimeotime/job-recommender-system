# Modeling and Evaluation Plan

Status: **temporarily settled on 2026-11-05**. The approach is deliberately small and is meant to grow in layers. Nothing here has been built yet. Every number below is an example, not a result.

## Goal
Input: one CV (PDF). Output: a ranked list of 10 relevant jobs. There is no data on who applied for or got which job, so the system is content-based: it compares the text of the CV with the text of each job.

## Why start simple
Judging relevance by hand is slow. The full plan (4 scores, a classifier, and a 30-CV rating study) could need up to about 1,500 ratings, roughly 7-8 hours. We therefore build in layers, rerun the same evaluation after each layer, and keep a layer only if it helps.

## Version 1 (build first)
**Model: TF-IDF + cosine similarity on job descriptions.**

| Step | What happens |
|---|---|
| 1 | Fit a TF-IDF vectorizer on the cleaned job descriptions (unsupervised, no labels) |
| 2 | Turn the CV text into a vector with the same vocabulary |
| 3 | Score every job by cosine similarity to the CV |
| 4 | Limit how many results may come from one company, then show the top 10 |

Only our own collected data is used: no pretrained models, no ready-made datasets (see the course rules in the project memory). Stopword lists and rule-based parsers are allowed.

## Later layers (add one at a time)
| Layer | Adds | Type |
|---|---|---|
| 2. LSA (`TruncatedSVD` on the TF-IDF matrix) | Matches related wording, not just identical words | Unsupervised |
| 3. Skill match and seniority mismatch | Matched/missing skills shown to the user | Rules, no training |
| 4. Job family classifier (logistic regression on TF-IDF) | Probability that the CV belongs to each field | Supervised, with weak labels from rules |
| 5. Weighted score and grid search | `score = a*LSA + b*P(family) + c*skill - d*seniority`, weights tuned on development CVs only | Tuning |

Open point: TF-IDF + cosine similarity involves almost no training. Whether it counts as enough machine learning for the course must be confirmed with the lecturer. Layer 4 is the clearest trained model if it is required.

## Job and CV fields ("job family")
Both jobs and CVs are labelled into one shared list of roughly 15 fields, so they can be compared. Example list: Software & IT, Data, Product, Design, Marketing, Sales, Customer Support, Finance, HR, Legal, Healthcare, Education, Operations & Logistics, Trades & Manufacturing, Admin.

| Item | Label comes from | Notes |
|---|---|---|
| Jobs | 1. Title keywords, 2. department/category, 3. otherwise left unlabelled | Departments are too messy alone: thousands of distinct values, some meaningless (`222`, `Others`, `All Departments`) |
| Enhancv CVs | Job title in the page URL, mapped with the same keyword rules; leftovers reviewed by hand | About 1,295 CVs |
| HireItPeople CVs | Site category, mapped by hand (27 categories); `79-other` and `91-hot` are not fields and are excluded | Almost all IT |

The labelling rules are checked by hand on 100-200 random labelled jobs, and that accuracy is reported, because the automatic metric below can only be as reliable as these labels.

## Evaluation for version 1
### A. Family Precision@10 (automatic)
For each CV with a usable field label: take the model's top 10 jobs and count how many have the same field as the CV. Average over all CVs.

Example: 6 of 10 recommended jobs are in the CV's field gives 0.6 for that CV.

- Always compared with a **random baseline** (10 random jobs per CV). A score is only meaningful relative to chance.
- It measures "right field", not "good fit". A senior role recommended to a junior still counts as correct.
- Only CVs with a usable label are counted, so the number of CVs tested will be below the 1,694 unique CV texts collected (1,295 Enhancv + 399 HireItPeople).
- Unlabelled jobs are neither matches nor misses.

### B. Small hand check (recommended, optional)
- 10 CVs, top 10 jobs each = 100 ratings, about 50 minutes.
- Rating: 0 = not relevant, 1 = partly relevant, 2 = good fit. Report Precision@10 (1 or 2 counts as relevant) and, if useful, nDCG@10.
- **Save every rating.** Later layers only need ratings for jobs no one has rated yet.

### Checks that keep the numbers honest
- **Hide job titles in test CVs** whenever the title supplied the label (Enhancv CVs contain their title in the text).
- **Do not feed labelling words to the model** when a classifier is added: remove title and department from its input.
- **Deduplicate jobs first**, cap jobs per company, and split training and test data by company.
- **Keep near-duplicate CVs on the same side** of any split (401 of the 800 HireItPeople pages repeat a text already seen).
- Tune on development CVs and use the test CVs once, at the end.

## Evaluation for later layers
| Comparison | Question |
|---|---|
| Random, popularity, TF-IDF, LSA vs. the full model | Does each step beat the simpler method? |
| Full model with one score removed at a time | Does each score help? |
| Same model with one cleaning step skipped | What did the data work add? (useful for the course report) |
| Larger hand-rated test (30 CVs, rated blind, two raters on a subset) | Stronger evidence, only if time allows |

Part-by-part checks to add as the parts appear: CV parsing (skills, level) against hand labels, job skill and seniority extraction on about 100 jobs, and classifier accuracy and macro-F1 on companies it never saw and on title-masked CVs.

## Limitations to state in the report
- Most CVs are website samples and some look invented, so results may not carry over fully to real CVs.
- HireItPeople is almost all IT, so non-IT evaluation relies on Enhancv.
- Ratings are human judgment, not hiring outcomes.
- A 10-CV hand check shows only large differences.
