from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


DATA_ROOT = Path(r"C:\Users\TRONG VAN\Downloads\data\preprocessed")
JOBS_PARQUET = DATA_ROOT / "jobs" / "08_final" / "jobs.parquet"
JOBS_LOG_DIR = DATA_ROOT / "jobs"

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "jd_focus"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

sns.set_theme(style="whitegrid", font="Segoe UI")
plt.rcParams.update(
    {
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12.5,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "legend.fontsize": 11,
        "legend.title_fontsize": 11.5,
        "figure.titlesize": 16,
        "figure.titleweight": "bold",
    }
)

PALETTE = {
    "jd": "#2563EB",
    "jd_dark": "#1E3A8A",
    "jd_light": "#60A5FA",
    "greenhouse": "#16A34A",
    "ashby": "#7C3AED",
    "lever": "#EA580C",
    "accent": "#F59E0B",
    "danger": "#DC2626",
    "teal": "#0D9488",
    "muted": "#64748B",
}


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_fig(fig: plt.Figure, filename: str) -> Path:
    out_path = FIG_DIR / filename
    fig.savefig(out_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")
    return out_path


def is_empty_series(s: pd.Series, include_unknown: bool = False) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.isna()
    str_s = s.astype("string").str.strip()
    bad = s.isna() | str_s.isin(["", "None", "nan", "NaN", "NULL", "null", "[]"])
    if include_unknown:
        bad = bad | str_s.str.lower().eq("unknown")
    return bad


def parse_list_len(val) -> int:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0
    if isinstance(val, (list, tuple, np.ndarray)):
        return len(val)
    if isinstance(val, str):
        s = val.strip()
        if not s or s == "[]":
            return 0
        try:
            parsed = json.loads(s)
            return len(parsed) if isinstance(parsed, list) else 1
        except json.JSONDecodeError:
            return 1
    return 1


def classify_seniority(titles: pd.Series) -> pd.Series:
    t = titles.fillna("").astype(str).str.lower()
    p_intern = re.compile(r"\b(?:intern|internship|co-op|coop)\b")
    p_mgr = re.compile(r"\b(?:manager|director|vp|vice president|head of|chief)\b")
    p_lead = re.compile(r"\b(?:staff|principal|lead|architect)\b")
    p_sr = re.compile(r"\b(?:senior|sr\.?)\b")
    p_jr = re.compile(r"\b(?:junior|jr\.?|entry[- ]level|associate)\b")

    res = np.full(len(t), "Mid / Unspecified", dtype=object)
    arr = t.tolist()
    for i, s in enumerate(arr):
        if p_intern.search(s):
            res[i] = "Intern / Co-op"
        elif p_mgr.search(s):
            res[i] = "Manager / Exec"
        elif p_lead.search(s):
            res[i] = "Staff / Lead / Arch"
        elif p_sr.search(s):
            res[i] = "Senior / Sr"
        elif p_jr.search(s):
            res[i] = "Junior / Associate"
    return pd.Series(res, index=titles.index)


def build_pipeline_and_filter_fig(logs: dict) -> dict:
    unify_log = logs["unify"]
    filter_log = logs["filter"]
    dedup_log = logs["dedup"]

    src_order = ["greenhouse", "ashby", "lever"]
    stage_rows = []
    for src in src_order:
        r_in = unify_log["sources"][src]["rows_out"]
        r_filt = filter_log["by_source"][src]["rows_out"]
        r_dedup = dedup_log["by_source"][src]["rows_out"]
        stage_rows.append(
            {
                "source": src,
                "unified": r_in,
                "filtered": r_filt,
                "deduplicated": r_dedup,
                "dropped_filter": r_in - r_filt,
                "dropped_dedup": r_filt - r_dedup,
                "dedup_reduction_pct": round((r_filt - r_dedup) / r_filt * 100, 2),
                "overall_retention_pct": round(r_dedup / r_in * 100, 2),
            }
        )
    stage_df = pd.DataFrame(stage_rows)
    stage_df.to_csv(TAB_DIR / "jd_pipeline_by_source.csv", index=False)

    tot_f = filter_log["total"]
    reasons = [
        ("not_english", "Not English"),
        ("not_a_job", "Not a job posting"),
        ("demo_board", "Demo / Sandbox board"),
        ("too_short", "Too short (<200 chars)"),
        ("test_posting", "Internal test posting"),
        ("unlisted", "Unlisted posting"),
    ]
    reason_df = pd.DataFrame(
        [{"reason": k, "label": lbl, "count": tot_f.get(k, 0)} for k, lbl in reasons]
    ).sort_values("count", ascending=True)
    reason_df.to_csv(TAB_DIR / "jd_filter_removed_reasons.csv", index=False)

    lang_tot = Counter()
    for src in src_order:
        for lg, cnt in filter_log["not_english_languages"][src].items():
            lang_tot[lg] += cnt
    lang_df = pd.DataFrame(lang_tot.most_common(), columns=["language", "count"])
    lang_df.to_csv(TAB_DIR / "jd_removed_non_english_langs.csv", index=False)

    fig = plt.figure(figsize=(13.2, 9.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.05, 0.95], width_ratios=[1.0, 1.15], hspace=0.40, wspace=0.62)

    ax = fig.add_subplot(gs[0, 0])
    m_df = stage_df.melt(
        id_vars="source",
        value_vars=["unified", "filtered", "deduplicated"],
        var_name="Stage",
        value_name="JDs",
    )
    m_df["Stage"] = m_df["Stage"].map(
        {"unified": "1. Unified Raw", "filtered": "2. Filtered", "deduplicated": "3. Deduplicated"}
    )
    sns.barplot(
        data=m_df,
        x="source",
        y="JDs",
        hue="Stage",
        palette=["#94A3B8", "#60A5FA", PALETTE["jd"]],
        ax=ax,
    )
    for c in ax.containers:
        ax.bar_label(c, labels=[f"{int(v/1000)}k" for v in c.datavalues], padding=3, fontsize=10.5, fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{int(y/1000)}k"))
    ax.set_ylim(0, stage_df["unified"].max() * 1.18)
    ax.set_title("A. JD Volume Retention by ATS Source", pad=10)
    ax.set_xlabel("ATS Source (Dedup drop: Lever 46.8%, GH 32.9%, Ashby 19.5%)", fontsize=11)
    ax.set_ylabel("Number of JDs")
    ax.legend(title="Stage", loc="upper right", frameon=True)

    ax = fig.add_subplot(gs[0, 1])
    bars = ax.barh(reason_df["label"], reason_df["count"], color=PALETTE["danger"])
    for bar, val in zip(bars, reason_df["count"]):
        ax.text(
            val + 260,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,} ({val/19710*100:.1f}%)",
            va="center",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_xlim(0, reason_df["count"].max() * 1.44)
    ax.set_xticks([0, 5000, 10000, 15000, 20000])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k" if x >= 1000 else "0"))
    ax.set_title("B. Breakdown of 19,710 Filtered Postings", pad=10)
    ax.set_xlabel("Dropped Postings")
    ax.grid(axis="y", visible=False)

    ax = fig.add_subplot(gs[1, :])
    lang_rev = lang_df.iloc[::-1]
    bars = ax.barh(lang_rev["language"], lang_rev["count"], color=PALETTE["accent"])
    for bar, val in zip(bars, lang_rev["count"]):
        ax.text(
            val + 70,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,} ({val/14696*100:.1f}%)",
            va="center",
            fontsize=11,
            fontweight="bold",
        )
    ax.set_xlim(0, lang_rev["count"].max() * 1.24)
    ax.set_title("C. Languages in 14,696 Non-English Drops", pad=10)
    ax.set_xlabel("Dropped Postings by Language")
    ax.grid(axis="y", visible=False)

    fig.suptitle(
        "JD Pipeline Funnel (324,858 -> 203,298): Retention, Filtering & Deduplication",
        y=0.99,
    )
    save_fig(fig, "01_jd_pipeline_filtering_dedup.png")

    return {"by_source": stage_rows, "filter_total": tot_f}


def build_missingness_and_audit_fig(jobs: pd.DataFrame) -> dict:
    key_cols = [
        ("company_name", False, "company_name"),
        ("family", False, "family"),
        ("department_raw", False, "department_raw"),
        ("team_raw", False, "team_raw"),
        ("country", False, "country"),
        ("region", False, "region"),
        ("workplace_type", True, "workplace_type (+unknown)"),
        ("employment_type", True, "employment_type (+unknown)"),
        ("salary_min_year", False, "salary_min_year"),
        ("salary_currency", False, "salary_currency"),
        ("posted_year", False, "posted_year"),
    ]
    sources = ["greenhouse", "ashby", "lever"]
    miss_records = []
    for col, inc_unk, label in key_cols:
        rec = {"field": label, "raw_col": col}
        overall_m = is_empty_series(jobs[col], include_unknown=inc_unk)
        rec["overall_pct"] = round(overall_m.mean() * 100, 2)
        rec["overall_count"] = int(overall_m.sum())
        for src in sources:
            sub = jobs.loc[jobs["source"] == src, col]
            rec[f"{src}_pct"] = round(is_empty_series(sub, include_unknown=inc_unk).mean() * 100, 2)
        miss_records.append(rec)

    miss_df = pd.DataFrame(miss_records)
    miss_df.to_csv(TAB_DIR / "jd_missingness_by_source.csv", index=False)

    loc_lens = jobs["locations"].apply(parse_list_len)
    title_lens = jobs["titles"].apply(parse_list_len)
    c_clean = jobs["country"].fillna("").astype(str).str.strip()
    s_min = pd.to_numeric(jobs["salary_min_year"], errors="coerce")
    s_max = pd.to_numeric(jobs["salary_max_year"], errors="coerce")
    curr = jobs["salary_currency"].fillna("").astype(str).str.strip()
    usd_bad = ((curr == "USD") & s_min.notna() & s_max.notna() & ((s_min < 15000) | (s_max > 600000) | (s_min > s_max))).sum()
    n_post = pd.to_numeric(jobs["n_postings"], errors="coerce").fillna(1)
    unlabelled_fam = is_empty_series(jobs["family"]).sum()
    unk_lang = (jobs["language"].fillna("").astype(str).str.strip() != "en").sum()

    audit_items = [
        ("Multi-location clusters (locations > 1)", int((loc_lens > 1).sum()), "country keeps only 1 representative value"),
        ("Deduplicated clusters (n_postings > 1)", int((n_post > 1).sum()), "Up to 4,379 postings merged into 1"),
        ("Multi-title clusters (titles > 1)", int((title_lens > 1).sum()), "Up to 606 distinct titles merged"),
        ("Unlabelled job family", int(unlabelled_fam), "4.71% unmatched by keyword rules"),
        ("USD salary outliers (<15k / >600k)", int(usd_bad), "Hourly/k-unit typos or extra-zero errors"),
        ("Split country code (UK vs GB)", int((c_clean == "UK").sum()), "194 postings use 'UK' instead of 'GB'"),
        ("'unknown' / non-EN language", int(unk_lang), "Plus borderline non-EN rows in checks/"),
    ]
    audit_df = pd.DataFrame(audit_items, columns=["issue", "count", "note"])
    audit_df["pct_of_total"] = (audit_df["count"] / len(jobs) * 100).round(2)
    audit_df.to_csv(TAB_DIR / "jd_data_quality_audit.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 11.4), gridspec_kw={"height_ratios": [1.3, 1.0], "hspace": 0.34})

    heat_df = miss_df.set_index("field")[["greenhouse_pct", "ashby_pct", "lever_pct", "overall_pct"]]
    heat_df.columns = ["Greenhouse\n(115,455)", "Ashby\n(50,273)", "Lever\n(37,570)", "Overall\n(203,298)"]
    sns.heatmap(
        heat_df,
        annot=True,
        fmt=".1f",
        annot_kws={"size": 12, "weight": "bold"},
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        linewidths=0.7,
        cbar_kws={"label": "% Missing / 'unknown'"},
        ax=axes[0],
    )
    axes[0].set_title("A. Systematic Missingness by ATS Source (%)", pad=10)
    axes[0].set_ylabel("")
    axes[0].tick_params(axis="x", rotation=0)

    ax = axes[1]
    aud_rev = audit_df.iloc[::-1]
    bars = ax.barh(aud_rev["issue"], aud_rev["count"], color=PALETTE["danger"])
    for bar, (_, row) in zip(bars, aud_rev.iterrows()):
        ax.text(
            row["count"] + 450,
            bar.get_y() + bar.get_height() / 2,
            f"{row['count']:,} ({row['pct_of_total']:.2f}%)",
            va="center",
            fontsize=11.5,
            fontweight="bold",
        )
    ax.set_xlim(0, aud_rev["count"].max() * 1.32)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k" if x >= 1000 else str(int(x))))
    ax.set_title("B. Data Quality Audit: Residual Issues & Risks", pad=10)
    ax.set_xlabel("Affected JDs")
    ax.grid(axis="y", visible=False)

    fig.suptitle(
        "JD Data Quality: Source Missingness & Pre-Modeling Issues",
        y=0.98,
    )
    save_fig(fig, "02_jd_missingness_and_quality_issues.png")

    return {
        "multi_location_count": int((loc_lens > 1).sum()),
        "multi_location_max": int(loc_lens.max()),
        "multi_title_count": int((title_lens > 1).sum()),
        "multi_title_max": int(title_lens.max()),
        "audit": audit_df.to_dict(orient="records"),
    }


def build_family_and_unlabelled_fig(jobs: pd.DataFrame) -> dict:
    fam = jobs["family"].fillna("").astype(str).str.strip().replace("", "(unlabelled)")
    fam_counts = fam.value_counts()
    fam_by_src = pd.crosstab(fam, jobs["source"], normalize="columns") * 100
    fam_by_src = fam_by_src.reindex(fam_counts.index)[["greenhouse", "ashby", "lever"]]

    fam_summary = pd.DataFrame({"total_count": fam_counts, "total_pct": (fam_counts / len(jobs) * 100).round(2)}).join(
        fam_by_src.round(2)
    )
    fam_summary.to_csv(TAB_DIR / "jd_family_by_source.csv")

    unlab = jobs.loc[fam == "(unlabelled)", "title"].fillna("").astype(str).str.strip().value_counts().head(12)
    unlab.rename_axis("title").reset_index(name="count").to_csv(TAB_DIR / "jd_top12_unlabelled_titles.csv", index=False)

    fam_from_dist = jobs["family_from"].fillna("").astype(str).str.strip().replace("", "(empty)").value_counts()

    fig = plt.figure(figsize=(12.8, 13.8))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.55, 1.0], width_ratios=[1.45, 0.95], hspace=0.28, wspace=0.12)

    ax = fig.add_subplot(gs[0, 0])
    fc_rev = fam_counts[::-1]
    colors_f = [PALETTE["danger"] if idx == "(unlabelled)" else PALETTE["jd"] for idx in fc_rev.index]
    bars = ax.barh(fc_rev.index, fc_rev.values, color=colors_f)
    for bar, val in zip(bars, fc_rev.values):
        ax.text(val + 500, bar.get_y() + bar.get_height() / 2, f"{val:,} ({val/len(jobs)*100:.1f}%)", va="center", fontsize=10.2, fontweight="bold")
    ax.set_xlim(0, fc_rev.max() * 1.40)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k"))
    ax.set_title("A. Distribution of 19 Job Families & (unlabelled)", pad=10)
    ax.set_xlabel("Number of JDs")
    ax.grid(axis="y", visible=False)

    ax = fig.add_subplot(gs[0, 1])
    sns.heatmap(
        fam_by_src,
        annot=True,
        fmt=".1f",
        annot_kws={"size": 10.5, "weight": "bold"},
        cmap="Blues",
        cbar_kws={"label": "% within ATS source"},
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("B. Family Share by ATS Source (%)", pad=10)
    ax.set_xlabel("ATS Source")
    ax.set_ylabel("")
    ax.set_yticklabels([])

    ax = fig.add_subplot(gs[1, :])
    un_rev = unlab[::-1]
    c_un = [PALETTE["danger"] if "Interested" in t or t == "Internship" else PALETTE["accent"] for t in un_rev.index]
    bars = ax.barh(un_rev.index, un_rev.values, color=c_un)
    for bar, val in zip(bars, un_rev.values):
        ax.text(val + 0.4, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=11, fontweight="bold")
    ax.set_xlim(0, un_rev.max() * 1.15)
    ax.set_title("C. Top 12 Titles in 9,572 Unlabelled JDs (red: generic prompt; amber: missed rule)", pad=10)
    ax.set_xlabel("JD Count")
    ax.grid(axis="y", visible=False)

    fig.suptitle(
        "JD Job Families: Market Structure, ATS Source Bias & Unlabelled Titles",
        y=0.985,
    )
    save_fig(fig, "03_jd_families_and_source_bias.png")

    return {
        "family_from": {str(k): int(v) for k, v in fam_from_dist.items()},
        "top5_families": fam_counts.head(5).to_dict(),
    }


def build_companies_and_dedup_fig(jobs: pd.DataFrame) -> dict:
    comp_key_full = jobs["source"].astype(str) + ":" + jobs["company_key"].astype(str)
    comp_counts = comp_key_full.value_counts()
    n_comp = len(comp_counts)
    total_jobs = len(jobs)

    cum_jobs_pct = np.cumsum(comp_counts.values) / total_jobs * 100
    comp_pct = np.arange(1, n_comp + 1) / n_comp * 100

    top1_idx = max(1, n_comp // 100)
    top10_idx = max(1, n_comp // 10)
    top1_share = float(comp_counts.iloc[:top1_idx].sum() / total_jobs * 100)
    top10_share = float(comp_counts.iloc[:top10_idx].sum() / total_jobs * 100)
    single_job_comps = int((comp_counts == 1).sum())

    top15 = comp_counts.head(15)
    top15.rename_axis("source_company").reset_index(name="job_count").to_csv(
        TAB_DIR / "jd_top15_companies.csv", index=False
    )

    mega = jobs.nlargest(8, "n_postings")[["job_id", "source", "company_key", "title", "country", "n_postings"]].copy()
    mega["n_locations"] = jobs.loc[mega.index, "locations"].apply(parse_list_len)
    mega["n_titles"] = jobs.loc[mega.index, "titles"].apply(parse_list_len)
    mega.to_csv(TAB_DIR / "jd_top8_mega_clusters.csv", index=False)

    fig = plt.figure(figsize=(13.2, 11.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], width_ratios=[0.95, 1.2], hspace=0.35, wspace=0.62)

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(comp_pct, cum_jobs_pct, color=PALETTE["jd"], linewidth=2.6, label="Actual distribution")
    ax.plot([0, 100], [0, 100], linestyle="--", color="#94A3B8", linewidth=1.8, label="Uniform baseline")
    ax.scatter([1, 10], [top1_share, top10_share], color=PALETTE["danger"], zorder=5, s=60)
    ax.annotate(
        f"Top 1% ({top1_idx} cos)\nholds {top1_share:.1f}% of JDs",
        xy=(1, top1_share),
        xytext=(24, top1_share - 4),
        arrowprops={"arrowstyle": "->", "color": PALETTE["danger"], "lw": 1.6},
        fontsize=10.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.92, "edgecolor": "none"},
    )
    ax.annotate(
        f"Top 10% ({top10_idx:,} cos)\nholds {top10_share:.1f}% of JDs",
        xy=(10, top10_share),
        xytext=(28, top10_share - 14),
        arrowprops={"arrowstyle": "->", "color": PALETTE["danger"], "lw": 1.6},
        fontsize=10.5,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.92, "edgecolor": "none"},
    )
    ax.set_title(f"A. Employer Concentration (N = {n_comp:,})", pad=10)
    ax.set_xlabel("% of Companies (ranked by JD count)")
    ax.set_ylabel("Cumulative % of JDs")
    ax.legend(loc="lower right", frameon=True)

    ax = fig.add_subplot(gs[0, 1])
    t15_rev = top15[::-1]
    t15_labels = [idx.split(":", 1)[1] for idx in t15_rev.index]
    c_cols = [PALETTE.get(idx.split(":")[0], PALETTE["jd"]) for idx in t15_rev.index]
    bars = ax.barh(t15_labels, t15_rev.values, color=c_cols)
    for bar, val in zip(bars, t15_rev.values):
        ax.text(val + 35, bar.get_y() + bar.get_height() / 2, f"{val:,}", va="center", fontsize=10.2, fontweight="bold")
    ax.set_xlim(0, t15_rev.max() * 1.24)
    ax.set_title("B. Top 15 Employers / Job Boards", pad=10)
    ax.set_xlabel("Deduplicated JDs")
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor=PALETTE["greenhouse"], label="Greenhouse"),
            Patch(facecolor=PALETTE["lever"], label="Lever"),
            Patch(facecolor=PALETTE["ashby"], label="Ashby"),
        ],
        loc="lower right",
        frameon=True,
        fontsize=10.2,
    )
    ax.grid(axis="y", visible=False)

    ax = fig.add_subplot(gs[1, :])
    mega_rev = mega.iloc[::-1].copy()
    mega_labels = [f"{r['title'][:36]}... ({r['company_key']})" if len(r["title"]) > 36 else f"{r['title']} ({r['company_key']})" for _, r in mega_rev.iterrows()]
    y = np.arange(len(mega_rev))
    h = 0.38
    ax.barh(y + h / 2, mega_rev["n_postings"], height=h, color=PALETTE["jd"], label="n_postings (merged)")
    ax.barh(y - h / 2, mega_rev["n_locations"], height=h, color=PALETTE["accent"], label="Distinct locations")
    for yi, np_v, nl_v in zip(y, mega_rev["n_postings"], mega_rev["n_locations"]):
        ax.text(np_v + 60, yi + h / 2, f"{np_v:,}", va="center", fontsize=10.5, fontweight="bold")
        ax.text(nl_v + 60, yi - h / 2, f"{nl_v:,}", va="center", fontsize=10.5, fontweight="bold")
    ax.set_yticks(y)
    ax.set_yticklabels(mega_labels)
    ax.set_xlim(0, mega_rev["n_postings"].max() * 1.18)
    ax.set_title("C. Top 8 Mega-Clusters (Multi-Location Postings Merged Into 1 JD)", pad=10)
    ax.set_xlabel("Count")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="y", visible=False)

    fig.suptitle(
        "JD Employers & Dedup Mega-Clusters: Long-Tail Concentration & Multi-Location Merging",
        y=0.985,
    )
    save_fig(fig, "04_jd_companies_and_dedup_clusters.png")

    return {
        "unique_companies": n_comp,
        "single_job_companies": single_job_comps,
        "top1_pct_share": round(top1_share, 2),
        "top10_pct_share": round(top10_share, 2),
    }


def build_seniority_and_text_req_fig(jobs: pd.DataFrame) -> dict:
    seniority = classify_seniority(jobs["title"])
    sen_counts = seniority.value_counts()
    sen_order = [
        "Manager / Exec",
        "Senior / Sr",
        "Staff / Lead / Arch",
        "Junior / Associate",
        "Intern / Co-op",
        "Mid / Unspecified",
    ]
    sen_counts = sen_counts.reindex(sen_order).fillna(0).astype(int)
    sen_df = sen_counts.rename_axis("seniority").reset_index(name="count")
    sen_df["pct"] = (sen_df["count"] / len(jobs) * 100).round(2)
    sen_df.to_csv(TAB_DIR / "jd_seniority_distribution.csv", index=False)

    fam = jobs["family"].fillna("").astype(str).str.strip().replace("", "(unlabelled)")
    top8_fams = fam.value_counts().head(8).index.tolist()
    sen_fam_ct = pd.crosstab(fam[fam.isin(top8_fams)], seniority[fam.isin(top8_fams)], normalize="index") * 100
    sen_fam_ct = sen_fam_ct.reindex(top8_fams)[sen_order]
    sen_fam_ct.round(2).to_csv(TAB_DIR / "jd_seniority_by_top8_families.csv")

    sample_desc = jobs["description"].sample(n=50000, random_state=42).fillna("").astype(str).tolist()
    p_bach = re.compile(r"\b(?:bachelor(?:'s)?|b\.s\.|b\.a\.|undergraduate degree)\b", re.I)
    p_mast = re.compile(r"\b(?:master(?:'s)?|m\.s\.|mba)\b", re.I)
    p_phd = re.compile(r"\b(?:ph\.?d\.?|doctorate)\b", re.I)
    p_exp = re.compile(r"\b(\d{1,2})\s*\+?\s*(?:-|to|\u2013)?\s*\d{0,2}\s*years?\s+(?:of\s+)?(?:relevant\s+|work\s+|industry\s+)?experience\b", re.I)

    skill_patterns = [
        ("Python", re.compile(r"\bpython\b", re.I)),
        ("Excel", re.compile(r"\bexcel\b", re.I)),
        ("AWS", re.compile(r"\baws\b|amazon web services", re.I)),
        ("SQL", re.compile(r"\bsql\b", re.I)),
        ("Agile / Scrum", re.compile(r"\b(?:agile|scrum)\b", re.I)),
        ("Salesforce", re.compile(r"\bsalesforce\b", re.I)),
        ("JavaScript / TS", re.compile(r"\b(?:javascript|typescript)\b", re.I)),
        ("Kubernetes", re.compile(r"\b(?:kubernetes|k8s)\b", re.I)),
        ("React", re.compile(r"\breact\b", re.I)),
        ("Java", re.compile(r"\bjava\b", re.I)),
        ("Docker", re.compile(r"\bdocker\b", re.I)),
        ("JIRA", re.compile(r"\bjira\b", re.I)),
        ("Git", re.compile(r"\bgit\b", re.I)),
        ("Tableau / PowerBI", re.compile(r"\b(?:tableau|power\s?bi)\b", re.I)),
        ("Apache Spark", re.compile(r"\b(?:apache\s+)?spark\b", re.I)),
        ("PyTorch / TensorFlow", re.compile(r"\b(?:pytorch|tensorflow)\b", re.I)),
    ]

    n_samp = len(sample_desc)
    deg_counts = Counter()
    exp_years_list = []
    skill_hits = Counter()

    for txt in sample_desc:
        if p_bach.search(txt):
            deg_counts["Bachelor / BS / BA"] += 1
        if p_mast.search(txt):
            deg_counts["Master / MS / MBA"] += 1
        if p_phd.search(txt):
            deg_counts["PhD / Doctorate"] += 1
        m_exp = p_exp.search(txt)
        if m_exp:
            deg_counts["Explicit years of experience"] += 1
            yrs = int(m_exp.group(1))
            if 0 < yrs <= 20:
                exp_years_list.append(yrs)
        for sk_name, pat in skill_patterns:
            if pat.search(txt):
                skill_hits[sk_name] += 1

    exp_buckets = pd.cut(
        pd.Series(exp_years_list),
        bins=[0, 2, 4, 7, 25],
        labels=["1-2 yrs", "3-4 yrs", "5-7 yrs", "8+ yrs"],
    ).value_counts().sort_index()

    skill_df = pd.DataFrame(
        [{"skill": k, "count_in_50k": v, "pct": round(v / n_samp * 100, 2)} for k, v in skill_hits.most_common()]
    )
    skill_df.to_csv(TAB_DIR / "jd_top_skills_50k_sample.csv", index=False)

    fig = plt.figure(figsize=(12.8, 10.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.15], width_ratios=[1.15, 1.0], hspace=0.45, wspace=0.30)

    ax = fig.add_subplot(gs[0, 0])
    s_rev = sen_df.iloc[::-1]
    s_cols = ["#94A3B8", "#38BDF8", "#0EA5E9", "#7C3AED", "#2563EB", "#1E3A8A"]
    bars = ax.barh(s_rev["seniority"], s_rev["count"], color=s_cols)
    for bar, (_, r) in zip(bars, s_rev.iterrows()):
        ax.text(r["count"] + 1500, bar.get_y() + bar.get_height() / 2, f"{r['count']:,} ({r['pct']:.1f}%)", va="center", fontsize=10.8, fontweight="bold")
    ax.set_xlim(0, s_rev["count"].max() * 1.44)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k"))
    ax.set_title("A. Seniority Mix from Title (203,298 JDs)", pad=10)
    ax.set_xlabel("Number of JDs")
    ax.grid(axis="y", visible=False)

    ax = fig.add_subplot(gs[0, 1])
    bars = ax.bar(exp_buckets.index.astype(str), exp_buckets.values, color=["#38BDF8", "#2563EB", "#1D4ED8", "#1E3A8A"])
    for bar, val in zip(bars, exp_buckets.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 140,
            f"{val:,}\n({val/len(exp_years_list)*100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
    ax.set_ylim(0, exp_buckets.max() * 1.50)
    ax.set_title(f"B. Required Years of Experience (n={len(exp_years_list):,})", pad=10)
    ax.set_ylabel("JDs with Explicit Experience")
    ax.text(
        0.03,
        0.96,
        (
            f"Degree mentions (50k sample):\n"
            f"- Bachelor: {deg_counts['Bachelor / BS / BA']/n_samp*100:.1f}%\n"
            f"- Master/MBA: {deg_counts['Master / MS / MBA']/n_samp*100:.1f}%\n"
            f"- PhD: {deg_counts['PhD / Doctorate']/n_samp*100:.1f}%"
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )

    ax = fig.add_subplot(gs[1, :])
    sen_fam_ct.plot(
        kind="barh",
        stacked=True,
        ax=ax,
        color=["#1E3A8A", "#2563EB", "#7C3AED", "#0EA5E9", "#38BDF8", "#CBD5E1"],
    )
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_title("C. Seniority Breakdown Across Top 8 Job Families (%)", pad=32)
    ax.set_xlabel("Share (%)")
    ax.set_ylabel("")
    ax.legend(
        title="",
        bbox_to_anchor=(0.5, 1.12),
        loc="upper center",
        ncol=6,
        frameon=True,
        fontsize=10.2,
        columnspacing=0.9,
        handletextpad=0.4,
    )

    fig.suptitle(
        "JD Seniority & Entry Requirements: Senior/Manager Roles Account for 48.2%",
        y=0.985,
    )
    save_fig(fig, "05_jd_seniority_and_text_requirements.png")

    desc_words = pd.Series([len(s.split()) for s in jobs["description"].fillna("").tolist()], index=jobs.index)
    top10_fams = fam.value_counts().head(10).index.tolist()
    len_fam_df = pd.DataFrame({"family": fam[fam.isin(top10_fams)], "desc_words": desc_words[fam.isin(top10_fams)]})
    order_med = len_fam_df.groupby("family")["desc_words"].median().sort_values(ascending=False).index.tolist()

    fam_len_stats = (
        pd.DataFrame({"family": fam, "desc_words": desc_words})
        .groupby("family")["desc_words"]
        .agg(["count", "median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)])
        .rename(columns={"<lambda_0>": "p25", "<lambda_1>": "p75"})
        .sort_values("median", ascending=False)
    )
    fam_len_stats.to_csv(TAB_DIR / "jd_desc_length_by_family.csv")

    fig, axes = plt.subplots(2, 1, figsize=(11.8, 11.8), gridspec_kw={"height_ratios": [1.0, 1.3], "hspace": 0.30})

    ax = axes[0]
    sns.boxplot(
        data=len_fam_df,
        y="family",
        x="desc_words",
        order=order_med,
        color="#60A5FA",
        showfliers=False,
        ax=ax,
    )
    ax.axvline(desc_words.median(), color=PALETTE["danger"], linestyle="--", linewidth=1.8, label=f"Dataset Median = {int(desc_words.median())} words")
    ax.set_title("A. Description Word Count Across Top 10 Families (no fliers)", pad=10)
    ax.set_xlabel("Words in description")
    ax.set_ylabel("")
    ax.legend(loc="lower right", frameon=True)

    ax = axes[1]
    sk_rev = skill_df.iloc[::-1]
    bars = ax.barh(sk_rev["skill"], sk_rev["pct"], color=PALETTE["teal"])
    for bar, (_, r) in zip(bars, sk_rev.iterrows()):
        ax.text(r["pct"] + 0.25, bar.get_y() + bar.get_height() / 2, f"{r['pct']:.1f}%", va="center", fontsize=11, fontweight="bold")
    ax.set_xlim(0, sk_rev["pct"].max() * 1.16)
    ax.set_title("B. Prevalence of 16 Hidden Skills in Description (50,000 JD Sample)", pad=10)
    ax.set_xlabel("Share of JDs Mentioning Skill (%) - Requires ESCO Extraction")
    ax.grid(axis="y", visible=False)

    fig.suptitle(
        "JD Text Content: Length Variation by Family & Unstructured Skill Demand",
        y=0.98,
    )
    save_fig(fig, "06_jd_text_length_and_top_skills.png")

    return {
        "seniority": sen_df.to_dict(orient="records"),
        "degree_pct_50k": {k: round(v / n_samp * 100, 2) for k, v in deg_counts.items()},
        "exp_years_median": float(np.median(exp_years_list)) if exp_years_list else None,
        "top_skills_50k": skill_df.to_dict(orient="records"),
    }


def build_geo_workplace_time_fig(jobs: pd.DataFrame) -> dict:
    c_clean = jobs["country"].fillna("").astype(str).str.strip().replace("", "(missing)")
    top_countries = c_clean.value_counts().head(12)
    top_countries.rename_axis("country").reset_index(name="count").to_csv(
        TAB_DIR / "jd_top12_countries.csv", index=False
    )

    wp = jobs["workplace_type"].fillna("unknown").astype(str).str.strip().replace("", "unknown")
    fam = jobs["family"].fillna("").astype(str).str.strip().replace("", "(unlabelled)")
    known_wp_mask = wp != "unknown"
    wp_fam = pd.crosstab(fam[known_wp_mask], wp[known_wp_mask], normalize="index") * 100
    for col in ["remote", "hybrid", "onsite"]:
        if col not in wp_fam.columns:
            wp_fam[col] = 0.0
    wp_fam = wp_fam[["remote", "hybrid", "onsite"]].sort_values("remote", ascending=False)
    wp_fam["known_count"] = fam[known_wp_mask].value_counts()
    wp_fam.round(2).to_csv(TAB_DIR / "jd_workplace_by_family.csv")

    yr = jobs["posted_year"].to_numpy(dtype="float64", na_value=np.nan)
    has_sal = jobs["salary_min_year"].notna()
    yr_buckets = [
        ("<= 2023", yr <= 2023),
        ("2024", yr == 2024),
        ("2025", yr == 2025),
        ("2026", yr == 2026),
    ]
    sal_yr_rows = []
    for lbl, mask in yr_buckets:
        cnt = int(mask.sum())
        disc = float(has_sal[mask].mean() * 100) if cnt > 0 else 0.0
        sal_yr_rows.append({"year_bucket": lbl, "job_count": cnt, "salary_disclosure_pct": round(disc, 2)})
    sal_yr_df = pd.DataFrame(sal_yr_rows)
    sal_yr_df.to_csv(TAB_DIR / "jd_salary_disclosure_by_year.csv", index=False)

    fig = plt.figure(figsize=(12.6, 13.4))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[0.95, 1.45], width_ratios=[1.2, 1.0], hspace=0.34, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    tc_rev = top_countries[::-1]
    c_cols = [PALETTE["danger"] if idx == "(missing)" else PALETTE["jd"] for idx in tc_rev.index]
    bars = ax.barh(tc_rev.index, tc_rev.values, color=c_cols)
    for bar, val in zip(bars, tc_rev.values):
        ax.text(val + 2200, bar.get_y() + bar.get_height() / 2, f"{val:,} ({val/len(jobs)*100:.1f}%)", va="center", fontsize=10.2, fontweight="bold")
    ax.set_xlim(0, tc_rev.max() * 1.42)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}k"))
    uk_cnt = int((c_clean == "UK").sum())
    gb_cnt = int((c_clean == "GB").sum())
    ax.set_title(f"A. Top 12 Countries (GB={gb_cnt:,} vs UK={uk_cnt:,})", pad=10)
    ax.set_xlabel("Number of JDs")
    ax.grid(axis="y", visible=False)

    ax = fig.add_subplot(gs[0, 1])
    bars = ax.bar(sal_yr_df["year_bucket"], sal_yr_df["salary_disclosure_pct"], color=["#94A3B8", "#60A5FA", "#2563EB", "#1E3A8A"])
    for bar, (_, r) in zip(bars, sal_yr_df.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            r["salary_disclosure_pct"] + 0.4,
            f"{r['salary_disclosure_pct']:.1f}%\n(n={r['job_count']:,})",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
        )
    ax.set_ylim(0, sal_yr_df["salary_disclosure_pct"].max() * 1.32)
    ax.set_title("B. Salary Disclosure Rate by Posted Year", pad=10)
    ax.set_ylabel("% of JDs with Salary Info")

    ax = fig.add_subplot(gs[1, :])
    wp_fam[["remote", "hybrid", "onsite"]].plot(
        kind="barh",
        stacked=True,
        ax=ax,
        color=[PALETTE["accent"], PALETTE["teal"], PALETTE["jd"]],
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_title(f"C. Workplace Type by Family (n={int(known_wp_mask.sum()):,} labelled JDs)", pad=32)
    ax.set_xlabel("Share (%)")
    ax.set_ylabel("")
    ax.legend(
        title="",
        bbox_to_anchor=(0.5, 1.07),
        loc="upper center",
        ncol=3,
        frameon=True,
        fontsize=11.5,
    )

    fig.suptitle(
        "JD Geography, Salary Transparency & Workplace Flexibility",
        y=0.985,
    )
    save_fig(fig, "07_jd_geography_workplace_and_time.png")

    return {"uk_count": uk_cnt, "gb_count": gb_cnt, "salary_by_year": sal_yr_rows}


def build_salary_deep_dive_fig(jobs: pd.DataFrame) -> dict:
    s_min = pd.to_numeric(jobs["salary_min_year"], errors="coerce")
    s_max = pd.to_numeric(jobs["salary_max_year"], errors="coerce")
    curr = jobs["salary_currency"].fillna("").astype(str).str.strip()

    has_sal = s_min.notna() & s_max.notna()
    usd_mask = has_sal & (curr == "USD")
    usd_clean_mask = usd_mask & (s_min >= 15000) & (s_max <= 600000) & (s_min <= s_max)

    df_sal = jobs.loc[usd_clean_mask, ["family", "title", "source"]].copy()
    df_sal["salary_mid"] = (s_min[usd_clean_mask] + s_max[usd_clean_mask]) / 2.0
    df_sal["spread_pct"] = (s_max[usd_clean_mask] - s_min[usd_clean_mask]) / s_min[usd_clean_mask] * 100
    df_sal["family_clean"] = df_sal["family"].fillna("").astype(str).str.strip().replace("", "(unlabelled)")
    df_sal["seniority"] = classify_seniority(df_sal["title"])

    curr_df = curr[has_sal].value_counts().head(10).rename_axis("currency").reset_index(name="count")
    curr_df.to_csv(TAB_DIR / "jd_salary_top10_currencies.csv", index=False)

    sen_order = [
        "Manager / Exec",
        "Staff / Lead / Arch",
        "Senior / Sr",
        "Mid / Unspecified",
        "Junior / Associate",
        "Intern / Co-op",
    ]
    sen_sal = (
        df_sal.groupby("seniority")["salary_mid"]
        .agg(["count", "median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)])
        .rename(columns={"<lambda_0>": "p25", "<lambda_1>": "p75"})
        .reindex(sen_order)
    )
    sen_sal.round(1).to_csv(TAB_DIR / "jd_clean_usd_salary_by_seniority.csv")

    fam_sal = (
        df_sal.groupby("family_clean")["salary_mid"]
        .agg(["count", "median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)])
        .rename(columns={"<lambda_0>": "p25", "<lambda_1>": "p75"})
        .sort_values("median", ascending=False)
    )
    fam_sal.round(1).to_csv(TAB_DIR / "jd_clean_usd_salary_by_family.csv")

    fig, axes = plt.subplots(2, 1, figsize=(11.8, 12.8), gridspec_kw={"height_ratios": [1.65, 1.0], "hspace": 0.28})

    ax = axes[0]
    sns.boxplot(
        data=df_sal,
        y="family_clean",
        x="salary_mid",
        order=fam_sal.index.tolist(),
        color="#60A5FA",
        showfliers=False,
        ax=ax,
    )
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${int(x/1000)}k"))
    ax.set_title("A. Clean USD Annual Salary (15k-600k USD) Across All 19 Families", pad=10)
    ax.set_xlabel("Salary Range Midpoint (USD / year)")
    ax.set_ylabel("")

    ax = axes[1]
    sns.boxplot(
        data=df_sal,
        y="seniority",
        x="salary_mid",
        order=sen_order,
        color=PALETTE["teal"],
        width=0.50,
        showfliers=False,
        ax=ax,
    )
    for idx_i, sen_name in enumerate(sen_order):
        med = sen_sal.loc[sen_name, "median"]
        cnt = int(sen_sal.loc[sen_name, "count"])
        ax.text(
            med,
            idx_i - 0.34,
            f"Med: ${med/1000:.1f}k (n={cnt:,})",
            ha="center",
            va="bottom",
            fontsize=10.8,
            fontweight="bold",
            color="#0F172A",
        )
    ax.set_ylim(len(sen_order) - 0.45, -0.75)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${int(x/1000)}k"))
    ax.set_xlim(0, 420000)
    ax.set_title("B. Clean USD Salary by Seniority (Sanity Check)", pad=10)
    ax.set_xlabel("Salary Range Midpoint (USD / year)")
    ax.set_ylabel("")

    fig.suptitle(
        f"JD Clean Salary Deep Dive (N = {len(df_sal):,} USD Postings): By Family & Seniority",
        y=0.98,
    )
    save_fig(fig, "08_jd_salary_deep_dive.png")

    return {
        "usd_clean_count": int(len(df_sal)),
        "usd_clean_median_mid": float(df_sal["salary_mid"].median()),
        "salary_spread_median_pct": round(float(df_sal["spread_pct"].median()), 2),
        "by_seniority": sen_sal.reset_index().to_dict(orient="records"),
    }


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading JD preprocessing logs and parquet...")
    logs = {
        "unify": load_json(JOBS_LOG_DIR / "02_unified" / "unify_log.json"),
        "filter": load_json(JOBS_LOG_DIR / "04_filtered" / "filter_log.json"),
        "dedup": load_json(JOBS_LOG_DIR / "05_deduplicated" / "dedup_log.json"),
    }
    jobs = pd.read_parquet(JOBS_PARQUET)
    print(f"Loaded Jobs: {jobs.shape}")

    metrics = {"total_jobs": int(len(jobs))}
    metrics["pipeline"] = build_pipeline_and_filter_fig(logs)
    metrics["quality"] = build_missingness_and_audit_fig(jobs)
    metrics["families"] = build_family_and_unlabelled_fig(jobs)
    metrics["companies"] = build_companies_and_dedup_fig(jobs)
    metrics["seniority_and_text"] = build_seniority_and_text_req_fig(jobs)
    metrics["geography_workplace_time"] = build_geo_workplace_time_fig(jobs)
    metrics["salary"] = build_salary_deep_dive_fig(jobs)

    with open(OUT_DIR / "jd_eda_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            metrics,
            f,
            ensure_ascii=False,
            indent=2,
            default=lambda x: int(x) if isinstance(x, np.integer) else float(x) if isinstance(x, np.floating) else str(x),
        )
    print(f"Saved {OUT_DIR / 'jd_eda_metrics.json'}")
    print("Done.")


if __name__ == "__main__":
    main()
