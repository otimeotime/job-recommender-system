#!/usr/bin/env python3
"""Score the word model on the test CVs with every measure and 95% intervals, next to TF-IDF alone
and to versions without one part. Run it with `python -m recommender.hybrid.report` (a few minutes);
it writes data/models/report.json and prints a table.
"""
import json

import numpy as np

from recommender.hybrid.data import MODELS, job_descriptions, load_cvs, split_cvs
from recommender.hybrid.evaluate import Judge, bootstrap, paired_difference, prepare_details
from recommender.hybrid.experiments import run
from recommender.hybrid.recommend import load_model

MEASURES = ["family_p10", "role_p10", "ndcg10", "mrr", "level_match", "skill_cover"]  # measures shown in the table
RANDOM_JOBS = 300  # random jobs used to estimate the random skill cover


def main():
    """Usage: Score all versions and save the report. Input: none. Output: none."""
    model = load_model()
    judge = Judge(model.jobs)
    _, test = split_cvs(load_cvs())
    facts = prepare_details(judge, test)

    # TF-IDF alone, then the final model without each of its parts in turn (ablation), then the final model.
    variants = {"tfidf only": {"tfidf": 1}}
    for name in model.weights:
        rest = {k: v for k, v in model.weights.items() if k != name}
        if len(model.weights) > 1 and any(v > 0 for v in rest.values()):
            variants[f"final without {name}"] = rest
    variants["final"] = model.weights
    recs = dict(zip(variants, run(model, test, list(variants.values()))))
    # The same model reading the CV with its target title left in: how much the title alone would give away.
    title_visible = test.assign(text_title_hidden=test.text)
    recs["final, title visible (reference only)"] = run(model, title_visible, [model.weights])[0]

    random_rows = np.random.default_rng(0).choice(len(model.jobs), RANDOM_JOBS, replace=False)
    wanted = np.unique(np.concatenate([np.concatenate(r) for r in recs.values()] + [random_rows]))
    job_text = job_descriptions(wanted)

    report = {"test_cvs": len(test), "weights": model.weights,
              "random": judge.random_baseline(facts) | judge.random_details(facts, [job_text[i] for i in random_rows]),
              "majority": judge.majority_baseline(facts), "models": {}, "final_vs_tfidf": {}}
    details = {}
    for name, r in recs.items():
        details[name] = judge.details(r, facts, job_text)
        report["models"][name] = {m: bootstrap(details[name][m]) for m in MEASURES} | judge.coverage(r)
    for m in MEASURES:
        report["final_vs_tfidf"][m] = paired_difference(details["final"][m], details["tfidf only"][m])

    (MODELS / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print_table(report)


def print_table(report):
    """Usage: Print the report.
    Input: report.
    Output: none.
    """
    head = "| Model | " + " | ".join(MEASURES) + " | jobs covered | companies/CV |"
    print(head)
    print("|" + "---|" * (len(MEASURES) + 3))
    rnd = report["random"]
    print("| random | " + " | ".join(str(rnd.get(m, "")) for m in MEASURES) + " | | |")
    for name, row in report["models"].items():
        cells = [f"{row[m]['mean']} ({row[m]['low']}-{row[m]['high']})" if row[m]["mean"] is not None else ""
                 for m in MEASURES]
        print(f"| {name} | " + " | ".join(cells) + f" | {row['jobs_recommended_share']} | {row['distinct_companies_per_cv']} |")
    print("\nfinal minus tfidf only (paired bootstrap):")
    for m, d in report["final_vs_tfidf"].items():
        print(f"  {m:12} {d['difference']:+.4f}  (95% {d['low']:+.4f} to {d['high']:+.4f}, p={d['p_value']})")


if __name__ == "__main__":
    main()
