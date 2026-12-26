#!/usr/bin/env python3
"""Fine-tuning all-MiniLM-L6-v2 on our own data, in two stages: the dense part of the hybrid (model/fuse.py).

Training data, built only from job postings and development CVs (never a test CV or a test label):

  A  job pairs     two postings whose normalised titles are equal (norm_title: lowercased, bracketed parts and
                   seniority words removed, "Senior Data Engineer II (Remote)" -> "data engineer"), from different
                   companies, both with at least MIN_DESC characters of description. At most CAP_PER_TITLE pairs
                   per title, so that "software engineer" does not dominate. The positive is the job text of
                   model/embed.py (title + description without boilerplate); the anchor is the same text without
                   its title, as a CV's title is hidden
  B  CV triplets   anchor clean_cv(text_title_hidden) of a development CV. Positive: a job whose title names the
                   CV's role (Judge.role_jobs of the CV title, Enhancv CVs); for a CV with none, a same-family job
                   among the first 50 of its candidate pool. Hard negative: a runner-up of the final model, a job
                   of another (known) family at ranks 30-150 of the CV's candidate pool that is not a role job
  batches          no two items of a batch share a key (A: the normalised title, B: the CV's normalised title), so
                   in-batch negatives are rarely false negatives

Training, stage A then stage B:

  stage A   A pairs for 1 epoch, from the pretrained model, in batches of 64 pairs
  stage B   B triplets for a 2-epoch schedule, from the stage-A model, in batches of 42 triplets (about the
            memory of 64 pairs), with gradient checkpointing (the same updates in a third of the GPU memory)
  both      sentence-transformers MultipleNegativesRankingLoss (scale 20 = temperature 0.05, cosine), fp16
            autocast, AdamW (lr 3e-5, weight decay 0.01), linear warm-up (10%) and decay, gradient clipping at 1.
            Max sequence length 256. The model is saved after each epoch

Selection: the development CVs are split 80/20 (heldout_split: StratifiedGroupKFold, 5 folds, seed 0, by family
and dup group). Stage B is first trained on the 80% part, and after each epoch the 20% held-out part is scored by
ordering its candidate pools (data/models/shared/candidates_dev.npz, model/candidates.py) by the dense cosine
alone (PoolEval), criterion nDCG@10: epoch 1 of the 2-epoch schedule was best. Stage B is then retrained on all
development CVs with the same schedule, and its epoch-1 checkpoint is the final model (ft-minilm-ab). The 80%
model of the same epoch (ft-minilm-ab-dev80) is kept: model/fuse.py tunes the hybrid's weights with it on the
held-out part, which it never saw.

Writes data/models/finetune/data/          A pairs, B triplets (row indices) and their stats
       data/models/finetune/runs/<run>/    the model after each epoch, train.json (losses, held-out scores, times)
       data/models/emb/<name>/             all jobs and CVs encoded by a run (format of model/embed.py)
       data/models/finetune/summary.json   every run's held-out scores, the training data, leakage checks
       data/models/finetune/finetune.log

    python -m model.finetune data                                                 # pairs and triplets, 1 min
    python -m model.finetune train a-p1 --stage a                                 # 15 min (GPU)
    python -m model.finetune train a1-then-b --stage b --init a-p1 --fold dev80   # 10 min: the epoch on held-out
    python -m model.finetune train ft-ab-dev --stage b --init a-p1 --fold dev     # 14 min: all development CVs
    python -m model.finetune encode a1-then-b ft-minilm-ab-dev80 --epoch 1        # all jobs and CVs, 5 min
    python -m model.finetune encode ft-ab-dev ft-minilm-ab --epoch 1 --selection-emb ft-minilm-ab-dev80
    python -m model.finetune report                                               # selection table, leakage
    python -m model.fuse                                                          # then the hybrid, dev and test
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from model import candidates, embed
from model.data import MODELS, load_cvs, load_jobs, split_cvs
from model.embed import CHARS_PER_TOKEN, CV_CHARS, job_keys, log, objective, quick, rows_of
from model.evaluate import Judge, prepare_details
from model.recommender import top_k
from model.text import clean_cv

OUT = MODELS / "finetune"
SEED = 0
BASE = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 256
TEXT_CHARS = MAX_LEN * CHARS_PER_TOKEN      # job texts are cut here before tokenising, as in embed.py
STAGES = {"a": {"epochs": 1, "batch": 64}, "b": {"epochs": 2, "batch": 42}}
LR = 3e-5
SCALE = 20.0
CAP_PER_TITLE = 25        # A pairs per normalised title
MIN_DESC = 300            # characters of description (after boilerplate removal) for a job to be in an A pair
ROLE_POS = 32             # B positives per CV from its role jobs
FAMILY_POS = 16           # B positives per CV with no role jobs (same-family jobs of its pool)
KEY_CAP_B = 128           # B triplets per normalised CV title (balances common roles)
NEG_RANKS = (30, 150)     # pool ranks of the hard negatives
FAMILY_POS_RANKS = 50     # pool ranks of the same-family positives

SENIORITY = re.compile(r"\b(?:senior|sr|junior|jr|lead|principal|staff|i{1,3}|iv|[1-4])\b")
LEVEL_PHRASE = re.compile(r"\b(?:entry|mid)\s*level\b")


def norm_title(title):
    """Lowercased, bracketed parts, punctuation and seniority words removed."""
    t = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", title.lower())
    t = LEVEL_PHRASE.sub(" ", re.sub(r"[^a-z0-9+#]+", " ", t))
    return " ".join(SENIORITY.sub(" ", t).split())


# Development split and the held-out scoring.

def heldout_split(dev):
    """(80% rows, 20% rows) of the development CVs: the first fold of a StratifiedGroupKFold."""
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(dev, dev.family, dev.group)
    train, held = next(folds)
    return np.sort(train), np.sort(held)


def subset_facts(facts, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx]) for k, v in facts.items()}


def fetch_texts(jobs, rows, max_chars=TEXT_CHARS):
    """{row: job text} (title + "\\n" + description without boilerplate) for the given rows, from the cache."""
    wanted = np.zeros(len(jobs), bool)
    wanted[np.asarray(rows, dtype=np.int64)] = True
    return {i: t for i, t in enumerate(embed.cached_texts(jobs, max_chars)) if wanted[i]}


def without_title(text, title):
    return text[len(title) + 1:] if text.startswith(title) else text


class PoolEval:
    """The held-out development CVs scored by ordering their candidate pools (the final model's 300 best jobs)
    by a dense cosine alone."""

    def __init__(self, jobs, dev, idx, judge, facts_dev):
        self.cand = candidates.load("dev", dev)["cand"][idx].astype(np.int64)
        self.judge = judge
        self.rows = np.unique(self.cand)
        self.pos = np.searchsorted(self.rows, self.cand)
        self.facts = subset_facts(facts_dev, idx)
        self.companies, self.postings = job_keys(jobs)

    def score(self, J_rows, Q):
        """J_rows: embeddings of self.rows; Q: embeddings of the held-out CVs (both L2-normalised)."""
        recs = []
        for i in range(len(Q)):
            U = self.cand[i]
            s = J_rows[self.pos[i]].astype(np.float32) @ Q[i].astype(np.float32)
            recs.append(U[top_k(s[None, :], self.companies[U], 10, 2, self.postings[U])[0]])
        dense = quick(self.judge, recs, self.facts)
        return {"dense": dense | {"objective": round(objective(dense), 4)}}


# Training data.

def job_pairs(jobs, lengths, cap=CAP_PER_TITLE, seed=SEED):
    """A: (row a, row b, title key) with equal normalised titles and different companies."""
    rng = np.random.default_rng(seed)
    companies, postings = job_keys(jobs)
    df = pd.DataFrame({"row": np.arange(len(jobs)), "key": [norm_title(t) for t in jobs.title],
                       "company": companies, "posting": postings,
                       "desc": lengths - jobs.title.str.len().to_numpy() - 1})
    df = df[(df.key != "") & (df.desc >= MIN_DESC)].drop_duplicates("posting")
    a, b, keys = [], [], []
    stats = {"jobs_eligible": int(len(df)), "titles": 0, "titles_capped": 0}
    for key, g in df.groupby("key", sort=True):
        if g.company.nunique() < 2:
            continue
        rows, comp = g.row.to_numpy(), g.company.to_numpy()
        n = min(cap, len(rows))
        stats["titles"] += 1
        stats["titles_capped"] += int(len(rows) > cap)
        for _ in range(n):
            i = rng.integers(len(rows))
            other = np.flatnonzero(comp != comp[i])
            j = other[rng.integers(len(other))]
            a.append(rows[i])
            b.append(rows[j])
            keys.append(key)
    per_title = pd.Series(keys).value_counts()
    stats |= {"pairs": len(a), "distinct_jobs": int(len(np.unique(np.r_[a, b]))),
              "pairs_per_title": {"max": int(per_title.max()), "median": float(per_title.median()),
                                  "mean": round(float(per_title.mean()), 2)},
              "top_titles": per_title.head(10).to_dict()}
    return np.array(a), np.array(b), np.array(keys, dtype=object), stats


def cv_triplets(cvs, pool_rows, pool, judge, jobs, seed=SEED):
    """B: (CV position in `cvs`, positive row, negative row, key, source) for development CVs only."""
    rng = np.random.default_rng(seed)
    family = jobs.family.to_numpy()
    out = []
    for i, (title, site, fam) in enumerate(zip(cvs.title, cvs.site, cvs.family)):
        cand = pool["cand"][pool_rows[i]].astype(np.int64)
        roles = judge.role_jobs(title) if site == "enhancv" else np.array([], dtype=int)
        if len(roles):
            pos, source = rng.choice(roles, min(ROLE_POS, len(roles)), replace=False), "role"
        else:
            same = cand[:FAMILY_POS_RANKS][family[cand[:FAMILY_POS_RANKS]] == fam]
            pos, source = same[:FAMILY_POS], "pool family"
        if not len(pos):
            continue
        lo, hi = NEG_RANKS
        neg = cand[lo:hi]
        neg = neg[(family[neg] != "") & (family[neg] != fam) & ~np.isin(neg, roles)]
        if not len(neg):  # a pool of one family: any other-family job of the pool, else of the corpus
            neg = cand[(family[cand] != "") & (family[cand] != fam) & ~np.isin(cand, roles)]
        if not len(neg):
            neg = np.flatnonzero((family != "") & (family != fam))
        key = norm_title(title) or title.lower()
        for p in pos:
            out.append((i, int(p), int(neg[rng.integers(len(neg))]), key, source))
    df = pd.DataFrame(out, columns=["cv", "pos", "neg", "key", "source"])
    # Balance common roles: at most KEY_CAP_B triplets per key, spread over that key's CVs.
    df = df.sample(frac=1, random_state=seed).groupby("key", group_keys=False).head(KEY_CAP_B).sort_index()
    return df.reset_index(drop=True)


def triplet_stats(df, cvs):
    return {"triplets": int(len(df)), "cvs": int(df.cv.nunique()), "cvs_in_set": int(len(cvs)),
            "by_source": df.source.value_counts().to_dict(), "keys": int(df.key.nunique()),
            "triplets_per_cv": {"mean": round(float(df.groupby("cv").size().mean()), 2),
                                "max": int(df.groupby("cv").size().max())},
            "by_site": cvs.site.iloc[df.cv.unique()].value_counts().to_dict()}


def cmd_data(args):
    jobs = load_jobs(["job_id", "title", "company_key", "family"])
    cvs = load_cvs()
    dev, test = split_cvs(cvs)
    judge = Judge(jobs)
    folder = args.out or OUT / "data"
    folder.mkdir(parents=True, exist_ok=True)
    t = time.time()
    lengths = np.array([len(x) for x in embed.cached_texts(jobs, embed.TEXT_CACHE_CHARS)])
    np.save(folder / "job_text_chars.npy", lengths.astype(np.int32))
    a, b, keys, stats_a = job_pairs(jobs, lengths)
    np.savez(folder / "pairs_a.npz", a=a, b=b, key=keys.astype(str))
    log(f"A: {stats_a['pairs']:,} pairs over {stats_a['titles']:,} titles ({time.time() - t:.0f} s)")
    pool = candidates.load("dev", dev)
    train_idx, held_idx = heldout_split(dev)
    stats = {"A": stats_a, "split": {"dev": len(dev), "train80": len(train_idx), "heldout20": len(held_idx)}}
    for fold, idx in (("dev80", train_idx), ("dev", np.arange(len(dev)))):
        part = dev.iloc[idx].reset_index(drop=True)
        assert not set(part.cv_id) & set(test.cv_id), "a test CV reached the training data"
        df = cv_triplets(part, idx, pool, judge, jobs)
        df["cv_id"] = part.cv_id.to_numpy()[df.cv]
        df.to_parquet(folder / f"triplets_b_{fold}.parquet", index=False)
        stats[f"B_{fold}"] = triplet_stats(df, part)
        log(f"B {fold}: {len(df):,} triplets from {df.cv.nunique()} CVs, {df.source.value_counts().to_dict()}")
    stats["settings"] = {"cap_per_title": CAP_PER_TITLE, "min_desc_chars": MIN_DESC, "role_pos": ROLE_POS,
                         "family_pos": FAMILY_POS, "key_cap_b": KEY_CAP_B, "neg_ranks": NEG_RANKS,
                         "family_pos_ranks": FAMILY_POS_RANKS, "seed": SEED}
    (folder / "stats.json").write_text(json.dumps(stats, indent=1, default=str), encoding="utf-8")


def arrange(keys, batch, rng, window=32, min_batch=8):
    """Item indices in batches of `batch`, in random order, so that no two items of a batch share a key (each item
    goes to the oldest open batch without its key). Incomplete batches of at least `min_batch` items are kept."""
    out, open_ = [], []
    for i in rng.permutation(len(keys)):
        k = keys[i]
        for b in open_:
            if k not in b[1]:
                b[0].append(i)
                b[1].add(k)
                if len(b[0]) == batch:
                    out.append(b[0])
                    open_.remove(b)
                break
        else:
            open_.append([[i], {k}])
            if len(open_) > window:  # a key too common to spread: close the fullest open batch early
                full = max(open_, key=lambda x: len(x[0]))
                open_.remove(full)
                if len(full[0]) >= min_batch:
                    out.append(full[0])
    out += [b[0] for b in open_ if len(b[0]) >= min_batch]
    return [np.array(b) for b in out]


def epoch_batches(keys, batch, rng):
    """One epoch: the batches of arrange(), in random order."""
    batches = arrange(keys, batch, rng)
    return [batches[i] for i in rng.permutation(len(batches))]


# Training.

def lr_lambda(total, warmup=0.1):
    w = max(1, int(total * warmup))
    return lambda step: min((step + 1) / w, max(0.0, (total - step) / max(1, total - w)))


def cmd_train(args):
    import torch
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
    torch.manual_seed(SEED)
    run_dir = OUT / "runs" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    stage_b = args.stage == "b"
    epochs, batch = STAGES[args.stage]["epochs"], STAGES[args.stage]["batch"]
    jobs = load_jobs(["job_id", "title", "company_key", "family"])
    dev, test = split_cvs(load_cvs())
    judge = Judge(jobs)
    _, held_idx = heldout_split(dev)
    pe = PoolEval(jobs, dev, held_idx, judge, prepare_details(judge, dev))
    folder = OUT / "data"
    if stage_b:
        df = pd.read_parquet(folder / f"triplets_b_{args.fold}.parquet")
        cv, keys = rows_of(dev.cv_id.tolist(), df.cv_id), df.key.to_numpy()
        pos, neg = df.pos.to_numpy(), df.neg.to_numpy()
        used = set(dev.cv_id.to_numpy()[cv])
        assert not used & set(test.cv_id), "test CV in training"
        if args.fold == "dev80":
            assert not used & set(dev.cv_id.to_numpy()[held_idx]), "held-out CV in training"
        job_rows = np.r_[pos, neg]
    else:
        f = np.load(folder / "pairs_a.npz")
        a, b, keys = f["a"], f["b"], f["key"]
        job_rows = np.r_[a, b]
    t = time.time()
    texts = fetch_texts(jobs, np.unique(np.concatenate([pe.rows, job_rows])))
    titles = jobs.title.to_numpy()
    log(f"{args.run}: {len(texts):,} job texts loaded in {time.time() - t:.0f} s")
    cv_text = [clean_cv(x)[:CV_CHARS] for x in dev.text_title_hidden]

    def columns(items):
        if stage_b:  # (CV, positive job, hard negative job)
            return [[cv_text[cv[i]] for i in items], [texts[pos[i]] for i in items], [texts[neg[i]] for i in items]]
        # (job without its title, as a CV's title is hidden; another company's job of the same title)
        return [[without_title(texts[a[i]], titles[a[i]]) for i in items], [texts[b[i]] for i in items]]

    init = str(OUT / "runs" / args.init / "final") if stage_b else BASE
    enc = SentenceTransformer(init, device="cuda")
    enc.max_seq_length = MAX_LEN
    if stage_b:
        enc[0].auto_model.gradient_checkpointing_enable()
    tokenize = getattr(enc, "preprocess", None) or enc.tokenize
    loss_fn = MultipleNegativesRankingLoss(enc, scale=SCALE)
    plan = [epoch_batches(keys, batch, np.random.default_rng(SEED + e)) for e in range(epochs)]
    total = sum(len(p) for p in plan)
    opt = torch.optim.AdamW(enc.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(total))
    scaler = torch.amp.GradScaler("cuda")
    report = {"run": args.run, "stage": args.stage, "base": BASE, "init": init, "fold": args.fold if stage_b else None,
              "epochs": epochs, "lr": LR, "batch": batch, "scale": SCALE, "max_len": MAX_LEN, "steps": total,
              "checkpointing": stage_b, "items": int(len(keys)), "uses_dev_cvs": stage_b,
              "train_cvs": int(len(set(cv))) if stage_b else 0, "heldout_cvs": int(len(held_idx)),
              "heldout_in_training": stage_b and args.fold == "dev",
              "versions": embed.library_versions(), "epoch_scores": [], "loss": []}

    def evaluate(tag):
        enc.eval()
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        with torch.autocast("cuda", dtype=torch.float16):
            J = embed.encode(enc, [texts[r] for r in pe.rows], 128)
            Q = embed.encode(enc, [cv_text[i] for i in held_idx], 32)
        torch.cuda.empty_cache()
        enc.train()
        s = pe.score(J, Q)
        report["epoch_scores"].append({"epoch": tag, **s})
        d = s["dense"]
        log(f"  {args.run} epoch {tag}: held-out dense family {d['family_p10']:.4f} role {d['role_p10']:.4f} "
            f"ndcg {d['ndcg10']:.4f}")

    log(f"{args.run}: {total} steps of {batch}, {len(keys):,} {'triplets' if stage_b else 'pairs'}")
    start, step = time.time(), 0
    torch.cuda.reset_peak_memory_stats()
    enc.train()
    for e, batches in enumerate(plan, 1):
        running = []
        for items in batches:
            feats = [{k: v.to("cuda") if torch.is_tensor(v) else v for k, v in tokenize(col).items()}
                     for col in columns(items)]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(feats, None)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
            running.append(loss.item())
            step += 1
            if step % 100 == 0 or step == total:
                el = time.time() - start
                report["loss"].append({"step": step, "loss": round(float(np.mean(running[-100:])), 4)})
                log(f"  {args.run} step {step}/{total} loss {np.mean(running[-100:]):.4f} "
                    f"{step / el:.2f} steps/s, about {(total - step) / (step / el) / 60:.1f} min left")
        report.setdefault("epoch_seconds", []).append(round(time.time() - start))
        evaluate(e)
        enc.save(str(run_dir / f"epoch{e}"))
    report["train_seconds"] = round(time.time() - start)
    report["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    best = max(report["epoch_scores"], key=lambda s: s["dense"]["ndcg10"])
    report["best_epoch"] = best["epoch"]
    if (run_dir / "final").exists():
        shutil.rmtree(run_dir / "final")
    shutil.copytree(run_dir / f"epoch{epochs}", run_dir / "final")
    (run_dir / "train.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"{args.run}: trained in {report['train_seconds'] / 60:.1f} min, peak GPU {report['peak_gpu_gb']} GB, "
        f"best epoch by held-out nDCG {best['epoch']}")


# Encoding all jobs and CVs.

def cmd_encode(args):
    import torch
    run_dir = OUT / "runs" / args.run
    report = json.loads((run_dir / "train.json").read_text(encoding="utf-8"))
    folder = run_dir / (f"epoch{args.epoch}" if args.epoch else "final")
    enc = embed.load_encoder(str(folder), MAX_LEN)
    jobs = load_jobs(["job_id", "title"])
    cvs = load_cvs()
    J, seconds = embed.encode_jobs(enc, args.name, jobs, embed.SPECS["minilm"]["batch"])
    t = time.time()
    C = embed.encode_cvs(enc, cvs.text_title_hidden.tolist())
    meta = {"model_id": f"fine-tuned {BASE} ({folder.relative_to(MODELS)})", "base_model": BASE,
            "revision": embed.revision(BASE), "max_length": MAX_LEN, "dim": int(J.shape[1]),
            "query_prompt": embed.QUERY_PROMPT, "passage_prompt": "",
            "job_input": f"{embed.JOB_INPUT}, cut at {MAX_LEN} tokens", "cv_input": embed.CV_INPUT,
            "encode_seconds_jobs": round(seconds), "jobs_per_second": round(len(jobs) / seconds, 1),
            "encode_seconds_cvs": round(time.time() - t, 1), "versions": embed.library_versions(),
            "training": {k: report.get(k) for k in ("run", "fold", "epochs", "lr", "batch", "uses_dev_cvs",
                                                    "train_cvs", "train_seconds", "init")}
            | {"stage": "b" if report["uses_dev_cvs"] else "a", "selection_emb": args.selection_emb,
               "epoch_used": args.epoch or report["epochs"]}}
    embed.save(args.name, J, C, cvs.cv_id, jobs.job_id, meta)
    log(f"{args.name}: {len(jobs):,} jobs in {seconds / 60:.1f} min, CVs in {meta['encode_seconds_cvs']} s")
    del enc
    torch.cuda.empty_cache()


# Report: the selection table and the leakage checks.

def selection_report():
    """Every run's held-out scores (best epoch by dense nDCG@10) and settings, into summary.json ("selection"),
    and a markdown table on screen."""
    rows = {}
    for f in sorted((OUT / "runs").glob("*/train.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        best = max(r["epoch_scores"], key=lambda e: e["dense"]["ndcg10"])
        keys = ("init", "fold", "epochs", "lr", "batch", "steps", "items", "uses_dev_cvs", "heldout_in_training",
                "train_seconds")
        rows[r["run"]] = {"stage": "b" if r["uses_dev_cvs"] else "a", "best_epoch": best["epoch"],
                          "heldout_dense": best["dense"], "epochs_dense": [e["dense"] for e in r["epoch_scores"]],
                          **{k: r.get(k) for k in keys}}
    path = OUT / "summary.json"
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    summary["selection"] = {"heldout": "20% of the development CVs (first StratifiedGroupKFold fold, 155 CVs); "
                                       "their candidate pools ordered by the dense cosine alone",
                            "runs": rows}
    summary["training_data"] = json.loads((OUT / "data" / "stats.json").read_text(encoding="utf-8"))
    print("| run | stage | init | best epoch | held-out family | role | nDCG@10 | train s | note |")
    for name, r in rows.items():
        d = r["heldout_dense"]
        note = "held-out CVs in training" if r.get("heldout_in_training") else ""
        print(f"| {name} | {r['stage']} | {r.get('init') or ''} | {r['best_epoch']} | {d['family_p10']} | "
              f"{d['role_p10']} | {d['ndcg10']} | {r.get('train_seconds', '')} | {note} |")
    return summary


def leakage_checks():
    """No test CV (and no held-out CV for the 80% runs) in any B training file; A uses no CV at all."""
    dev, test = split_cvs(load_cvs())
    _, held_idx = heldout_split(dev)
    held = set(dev.cv_id.iloc[held_idx])
    out = {"A_pairs": "job postings only (pairs_a.npz holds job rows); no CV is read"}
    for fold in ("dev80", "dev"):
        ids = set(pd.read_parquet(OUT / "data" / f"triplets_b_{fold}.parquet").cv_id)
        out[f"B_{fold}"] = {"cvs": len(ids), "test_cvs": len(ids & set(test.cv_id)),
                            "not_development_cvs": len(ids - set(dev.cv_id)), "heldout_cvs": len(ids & held)}
        assert not ids & set(test.cv_id) and ids <= set(dev.cv_id)
    assert not out["B_dev80"]["heldout_cvs"]
    out["labels"] = ("B positives come from Judge.role_jobs(dev CV title) and the dev CV family; nothing is "
                     "derived from a test CV. Hybrid weights and every setting were fixed on development CVs")
    return out


def cmd_report(args):
    summary = selection_report()
    summary["leakage_checks"] = leakage_checks()
    summary["versions"] = embed.library_versions()
    summary["chosen"] = {"ft-minilm-ab": "stage A (run a-p1: A pairs, 1 epoch), then stage B on all development "
                                         "CVs (run ft-ab-dev), epoch-1 checkpoint of its 2-epoch schedule: the best "
                                         "epoch of run a1-then-b on the held-out part",
                         "ft-minilm-ab-dev80": "run a1-then-b epoch 1 (stage B on the 80% part), used to tune the "
                                               "hybrid weights of ft-minilm-ab on the 20% held-out part"}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"leakage checks: {summary['leakage_checks']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data")
    p.add_argument("--out", type=Path, help="write the files to this folder instead (to check a rerun)")
    p = sub.add_parser("train")
    p.add_argument("run")
    p.add_argument("--stage", required=True, choices=list(STAGES), help="a: job pairs; b: CV triplets")
    p.add_argument("--init", help="stage b: start from runs/<init>/final, the stage-A run")
    p.add_argument("--fold", choices=["dev80", "dev"], help="stage b: the development CVs it may use")
    p = sub.add_parser("encode")
    p.add_argument("run")
    p.add_argument("name")
    p.add_argument("--epoch", type=int)
    p.add_argument("--selection-emb", help="emb dir of the same setting trained on the 80%% part")
    sub.add_parser("report")
    args = parser.parse_args()
    if args.cmd == "train" and args.stage == "b" and not (args.init and args.fold):
        parser.error("stage b needs --init and --fold")
    log_dir = getattr(args, "out", None) or OUT
    log_dir.mkdir(parents=True, exist_ok=True)
    embed.LOG_FILE = log_dir / "finetune.log"
    log(f"python -m model.finetune {' '.join(sys.argv[1:])}")
    import transformers
    transformers.logging.set_verbosity_error()
    {"data": cmd_data, "train": cmd_train, "encode": cmd_encode, "report": cmd_report}[args.cmd](args)
    log("done")


if __name__ == "__main__":
    main()
