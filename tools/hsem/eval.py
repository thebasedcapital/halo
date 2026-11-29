#!/usr/bin/env python3
"""Scores the pre-registered HSEM1 query set (tools/hsem/queries.json).

Inputs (all produced by run_demo.sh):
  --hsem FILE      JSONL from `halo_archive_cli semantic ... --limit N` (hits carry start/end byte ranges)
  --hidx DIR       per-query JSON from `halo_container_cli search PASSAGES.halo Q --limit N`
  --hrr  DIR       per-query JSON from `halo_container_cli search PASSAGES.halo Q --limit N --hrr`
Passage files are named pNNN.txt, NNN = passage id of the shared plan.

Systems: HSEM1, HRR, HIDX4, and RRF(HIDX4,HSEM1) (reciprocal rank fusion, k=60, over the full ranked lists).
Metrics at k=10: recall@10 (relevant retrieved / relevant), nDCG@10 (binary gain), hit@10, MRR@10.
"""
import argparse, json, math, os, random, re, sys

K = 10


def metrics(ranked, relevant):
    rel = set(relevant)
    top = ranked[:K]
    hits = [1 if p in rel else 0 for p in top]
    recall = sum(hits) / len(rel)
    dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hits))
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), K)))
    mrr = next((1 / (i + 1) for i, h in enumerate(hits) if h), 0.0)
    return {"recall": recall, "ndcg": dcg / idcg, "hit": 1.0 if any(hits) else 0.0, "mrr": mrr}


def rrf(lists, k=60):
    score = {}
    for lst in lists:
        for r, p in enumerate(lst):
            score[p] = score.get(p, 0.0) + 1.0 / (k + r + 1)
    return [p for p, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--hsem", required=True, action="append", help="LABEL=FILE (repeatable)")
    ap.add_argument("--hidx", required=True)
    ap.add_argument("--hrr", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    spec = json.load(open(args.queries))
    ranges = spec["passage_ranges"]
    start_to_id = {s: i for i, (s, _e) in enumerate(ranges)}
    queries = spec["queries"]

    def passage_files(path):
        d = json.load(open(path))
        rows = d if isinstance(d, list) else d.get("results", [])
        out = []
        for row in rows:
            m = re.search(r"p(\d+)\.txt$", row.get("path", ""))
            if m:
                out.append(int(m.group(1)))
        return out

    hsem_runs = {}
    for item in args.hsem:
        label, path = item.split("=", 1)
        byq = {}
        for line in open(path):
            row = json.loads(line)
            byq[row["query"]] = ([start_to_id[h["start"]] for h in row["hits"]], row["embed_ms"])
        hsem_runs[label] = byq

    systems = {}
    per_query = []
    for q in queries:
        qi = q["id"]
        hidx = passage_files(os.path.join(args.hidx, qi + ".json"))
        hrr = passage_files(os.path.join(args.hrr, qi + ".json"))
        row = {"id": qi, "cls": q["cls"], "text": q["text"], "relevant": q["relevant"], "systems": {}}
        runs = {"HIDX4": hidx, "HRR": hrr}
        for label, byq in hsem_runs.items():
            runs[label] = byq[q["text"]][0]
        main_label = list(hsem_runs)[0]
        runs["RRF(HIDX4,%s)" % main_label] = rrf([hidx, runs[main_label]])
        for name, ranked in runs.items():
            row["systems"][name] = {"top10": ranked[:K], **metrics(ranked, q["relevant"])}
        per_query.append(row)

    def agg(rows, name):
        n = len(rows)
        return {m: sum(r["systems"][name][m] for r in rows) / n for m in ("recall", "ndcg", "hit", "mrr")}

    names = list(per_query[0]["systems"])
    classes = {
        "exact": [r for r in per_query if r["cls"] == "exact"],
        "paraphrase": [r for r in per_query if r["cls"] == "paraphrase"],
        "conceptual": [r for r in per_query if r["cls"] == "conceptual"],
        "semantic (paraphrase+conceptual)": [r for r in per_query if r["cls"] != "exact"],
        "all": per_query,
    }
    summary = {c: {n: agg(rows, n) | {"queries": len(rows)} for n in names} for c, rows in classes.items()}
    latency = {label: sorted(v[1] for v in byq.values()) for label, byq in hsem_runs.items()}
    json.dump({"summary": summary, "per_query": per_query, "embed_ms": latency}, open(args.out, "w"), indent=1)

    print(f"{'class':36s} {'system':22s} {'recall@10':>9s} {'nDCG@10':>8s} {'hit@10':>7s} {'MRR':>6s}")
    for c, rows in summary.items():
        for n in names:
            s = rows[n]
            print(f"{c + ' (n=%d)' % s['queries']:36s} {n:22s} {s['recall']*100:9.1f} {s['ndcg']*100:8.1f} {s['hit']*100:7.1f} {s['mrr']*100:6.1f}")
        print()
    # Paired bootstrap over queries (seed 1, 10000 resamples): is HSEM1 - HRR on the semantic class >= +10 points?
    sem = classes["semantic (paraphrase+conceptual)"]
    rng = random.Random(1)
    boot = {}
    for label in hsem_runs:
        for metric in ("recall", "ndcg"):
            d = [r["systems"][label][metric] - r["systems"]["HRR"][metric] for r in sem]
            samples = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(10000))
            boot[f"{label}-HRR {metric}@10"] = {"mean": sum(d) / len(d), "ci95": [samples[249], samples[9749]], "p_ge_10pts": sum(x >= 0.10 for x in samples) / len(samples)}
    json.dump({"summary": summary, "bootstrap_semantic_vs_hrr": boot, "per_query": per_query, "embed_ms": latency}, open(args.out, "w"), indent=1)
    for k, v in boot.items():
        print(f"paired bootstrap, semantic class: {k}: {v['mean']*100:+.1f} pts, 95% CI [{v['ci95'][0]*100:+.1f}, {v['ci95'][1]*100:+.1f}], P(>= +10 pts) = {v['p_ge_10pts']:.3f}")
    print()
    for label, lat in latency.items():
        print(f"{label}: query embed ms  median {lat[len(lat)//2]:.0f}  min {lat[0]:.0f}  max {lat[-1]:.0f}")


if __name__ == "__main__":
    main()
