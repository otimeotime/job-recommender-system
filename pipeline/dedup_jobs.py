#!/usr/bin/env python3
"""Stage 05 (J4): merge duplicate postings, keeping one row per distinct job.

Reads  data/preprocessed/jobs/04_filtered/jobs.csv
Writes data/preprocessed/jobs/05_deduplicated/jobs.csv        one row per job
       data/preprocessed/jobs/05_deduplicated/merge_map.csv   every merged row -> the row kept
       data/preprocessed/jobs/05_deduplicated/dedup_log.json

Two rows are the same job when they belong to the same company and
  (a) exact:  their descriptions are identical after lowercasing and collapsing spaces, or
  (b) near:   they share the same core title (the title before " - ", " | ", "(" or ",",
              which usually holds a city or store) and their descriptions are at least
              NEAR_THRESHOLD similar.
Similarity is the Jaccard overlap of the sets of 5-word sequences ("shingles") in the two
descriptions, estimated with MinHash (NUM_HASHES hash functions): the share of hash functions
whose smallest value agrees between two texts estimates their Jaccard overlap.

"Same company" uses the board name with everything except letters and digits removed, so the
same company collected from two sources (for example Lever and Ashby) also merges.

The row kept is the most recently posted one (then the longest). It gets three new columns:
n_postings (how many rows were merged into it) and locations (every distinct location of the
merged rows, as a JSON list), plus titles (every distinct title of the merged rows, the kept
row's first, because a few companies reuse one text for differently titled roles). No cap per company is applied here: the cap belongs to the
ranking step, where it limits results shown, not jobs stored.

    python -m pipeline.dedup_jobs
"""
import hashlib
import json
import re
import zlib
from collections import Counter, defaultdict
from itertools import chain

import numpy as np

from pipeline.stage import JOBS, Timer, progress, read_rows, row_writer, write_log
from pipeline.text import norm_for_hash, norm_key

IN = JOBS / "04_filtered/jobs.csv"
OUT_DIR = JOBS / "05_deduplicated"
SHINGLE = 5
NUM_HASHES = 64
NEAR_THRESHOLD = 0.9
_rng = np.random.default_rng(42)
SEEDS = _rng.integers(1, 2**63, NUM_HASHES, dtype=np.uint64)
MULTS = _rng.integers(1, 2**63, NUM_HASHES, dtype=np.uint64) | np.uint64(1)
WORD_RE = re.compile(r"\w+")
CORE_SPLIT_RE = re.compile(r"\s[-–—|/]\s|\(|\[|,|\|")


def core_title(title):
    """'Physician Assistant (PA) - Austin, TX' -> 'physician assistant'."""
    return re.sub(r"\s+", " ", CORE_SPLIT_RE.split(title or "", maxsplit=1)[0]).strip().lower()


def minhash(text):
    """MinHash signature of the text's 5-word shingles (uint64 array of NUM_HASHES values)."""
    words = WORD_RE.findall(text.lower())
    if len(words) < SHINGLE:
        words = words + [""] * (SHINGLE - len(words))
    ids = np.fromiter((zlib.crc32(w.encode()) for w in words), dtype=np.uint64, count=len(words))
    # Hash of each 5-word window, combined from the word hashes (overflow wraps, as intended).
    with np.errstate(over="ignore"):
        h = np.zeros(len(words) - SHINGLE + 1, dtype=np.uint64)
        for k in range(SHINGLE):
            h = h * np.uint64(1_000_003) + ids[k:len(ids) - SHINGLE + 1 + k]
        h = np.unique(h)
        # NUM_HASHES different hash functions: multiply-xorshift with different seeds.
        mixed = (h[:, None] ^ SEEDS[None, :]) * MULTS[None, :]
        mixed ^= mixed >> np.uint64(29)
    return mixed.min(axis=0)


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i, j):
        self.parent[self.find(i)] = self.find(j)


def near_pairs(indices, signatures, threshold=NEAR_THRESHOLD):
    """Yield (i, j, similarity) for pairs in one group whose estimated similarity >= threshold."""
    sigs = signatures[indices]
    for a in range(len(indices) - 1):
        agree = (sigs[a + 1:] == sigs[a]).mean(axis=1)
        for b in np.nonzero(agree >= threshold)[0]:
            yield indices[a], indices[a + 1 + b], float(agree[b])


def main():
    timer = Timer()
    # Pass 1: one small record per row (no description text kept in memory).
    meta, sigs = [], []
    for n, row in enumerate(read_rows(IN), 1):
        text = row["description"]
        meta.append((row["job_id"], row["source"], norm_key(row["company_key"]), core_title(row["title"]),
                     hashlib.md5(norm_for_hash(text).encode()).digest(), row["posted_at"], len(text)))
        sigs.append(minhash(text))
        progress(n, label="rows hashed")
    signatures = np.vstack(sigs)
    del sigs
    total = len(meta)
    uf = UnionFind(total)
    how = {}  # index -> "exact" when it repeats an earlier row's description

    # (a) exact duplicates within a company
    first_seen = {}
    for i, (_, _, company, _, digest, _, _) in enumerate(meta):
        key = (company, digest)
        if key in first_seen:
            uf.union(i, first_seen[key])
            how[i] = "exact"
        else:
            first_seen[key] = i

    # (b) near duplicates within company + core title, among rows not already merged
    groups = defaultdict(list)
    for i, (_, _, company, title, _, _, _) in enumerate(meta):
        if i not in how:
            groups[(company, title)].append(i)
    near_similarities = []
    biggest_group = max((len(g) for g in groups.values()), default=0)
    for members in groups.values():
        if len(members) < 2:
            continue
        for i, j, sim in near_pairs(np.array(members), signatures):
            if uf.find(i) != uf.find(j):
                uf.union(i, j)
                near_similarities.append(sim)

    # choose the row kept in each cluster: most recent posting, then longest description
    clusters = defaultdict(list)
    for i in range(total):
        clusters[uf.find(i)].append(i)
    keeper_of = {}
    for members in clusters.values():
        best = max(members, key=lambda i: (meta[i][5], meta[i][6]))
        for i in members:
            keeper_of[i] = best
    keep_ids = {meta[i][0]: len(clusters[uf.find(i)]) for i in set(keeper_of.values())}

    # Pass 2: collect locations per kept row, then write
    kept_index = {meta[i][0]: i for i in set(keeper_of.values())}
    locations, titles = defaultdict(list), defaultdict(list)
    for i, row in enumerate(read_rows(IN)):
        locs = [row["location_raw"]]
        if row["all_locations_raw"]:
            try:
                locs += json.loads(row["all_locations_raw"])
            except ValueError:
                pass
        target = meta[keeper_of[i]][0]
        if row["title"] not in titles[target]:
            titles[target].append(row["title"])
        for loc in locs:
            if loc and loc not in locations[target]:
                locations[target].append(loc)

    merge_counts = Counter()
    sources_kept = Counter()
    rows = read_rows(IN)
    first = next(rows)
    columns = list(first) + ["n_postings", "locations", "titles"]
    with row_writer(OUT_DIR / "jobs.csv", columns) as write, \
            row_writer(OUT_DIR / "merge_map.csv", ["job_id", "kept_job_id", "match"]) as write_map:
        for i, row in enumerate(chain([first], rows)):
            keeper = keeper_of[i]
            if keeper == i:
                row["n_postings"] = keep_ids[row["job_id"]]
                row["locations"] = locations[row["job_id"]]
                row["titles"] = titles[row["job_id"]]
                write(row)
                sources_kept[row["source"]] += 1
            else:
                match = "exact" if meta[i][4] == meta[keeper][4] else "near"
                write_map({"job_id": row["job_id"], "kept_job_id": meta[keeper][0], "match": match})
                merge_counts[(row["source"], match)] += 1

    sizes = Counter(len(m) for m in clusters.values())
    rows_in_by_source = Counter(m[1] for m in meta)
    sims = np.array(near_similarities) if near_similarities else np.array([0.0])
    log = {
        "input": str(IN), "output": str(OUT_DIR / "jobs.csv"),
        "shingle_words": SHINGLE, "num_hashes": NUM_HASHES, "near_threshold": NEAR_THRESHOLD,
        "rows_in": total, "rows_out": len(keep_ids),
        "rows_merged_exact": sum(v for (s, m), v in merge_counts.items() if m == "exact"),
        "rows_merged_near": sum(v for (s, m), v in merge_counts.items() if m == "near"),
        "by_source": {s: {"rows_in": rows_in_by_source[s], "rows_out": sources_kept[s],
                          "merged_exact": merge_counts[(s, "exact")], "merged_near": merge_counts[(s, "near")]}
                      for s in sorted(rows_in_by_source)},
        "cluster_sizes": {str(k): v for k, v in sorted(sizes.items())[:15]},
        "largest_clusters": sorted((len(m) for m in clusters.values()), reverse=True)[:10],
        "largest_title_group_compared": biggest_group,
        "near_pair_similarity": {"pairs_merged": len(near_similarities),
                                 "min": round(float(sims.min()), 3), "median": round(float(np.median(sims)), 3)},
        **timer.stamp(),
    }
    write_log(OUT_DIR / "dedup_log.json", log)
    return log


if __name__ == "__main__":
    main()
