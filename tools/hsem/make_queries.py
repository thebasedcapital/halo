#!/usr/bin/env python3
"""Generates tools/hsem/queries.json: the pre-registered HSEM1 evaluation set.

Relevance labels were written by hand from reading the corpus passages
(tools/hsem/passages.py plan over enwik8_100k) BEFORE any retrieval system was
run. Exact-class labels are the passages containing the quoted substring
verbatim (case-sensitive); paraphrase/conceptual labels are hand-picked
passage ids. Nothing in this file was changed after the ranking run.
"""
import json, hashlib, sys, os
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import passages

corpus = open(sys.argv[1], "rb").read()
plan = passages.plan(corpus)
text = [corpus[s:e].decode("utf8") for s, e in plan]

EXACT = [  # (query text == substring)
    "Makhnovshchina", "Dielo Truda", "Quiet Rumors", "Le Libertaire", "299.00",
    "Reclaim the Streets", "echolalia", "Nouveaux voyages", "Dynamost", "Starhawk",
    "Plekhanov", "Leo Kanner",
]
PARAPHRASE = [
    ("Who first adopted the self-description of someone opposed to rulers, in a book answering what ownership is?", [11, 12]),
    ("Workers laying down their tools together to topple the existing order", [22, 23]),
    ("Individual acts of bloodshed meant to spark popular revolt in the late 1800s", [20, 21]),
    ("A faith-based tradition that treats the Gospel's teachings as incompatible with earthly governments", [31, 32]),
    ("Rock bands whose lyrics promote a rebellious lack-of-rulers worldview", [56]),
    ("Rejecting factory-based modern society and wanting to live like early foragers", [38, 39]),
    ("Playing back what one has heard, over and over, as a speech characteristic", [82]),
    ("Kids who wave their limbs or line up toys for hours", [84]),
    ("Is the surge in reported cases real or an artefact of changed detection?", [96, 97]),
    ("The official psychiatric handbook's checklist for the condition", [88, 89, 90]),
    ("Why the first international federation of labour broke apart in the early 1870s", [16, 17]),
    ("Women's liberation thinkers within the movement against rulers", [33, 34, 35]),
]
CONCEPTUAL = [
    ("arguments that a society without government is impractical or naive", [51, 52, 53, 54]),
    ("the rivalry between statist and anti-statist currents of the left", [16, 17, 26]),
    ("ancient and early-modern precursors of the idea that rulers are unnecessary", [7, 8, 9, 10]),
    ("how markets and private ownership figure in stateless political thought", [14, 15, 36, 37]),
    ("relationship between technology, networks and abandoning ownership claims", [48]),
    ("the debate over whether a developmental condition should be cured or accepted", [72, 100]),
    ("how people with this condition interact socially and understand other minds", [77, 78]),
    ("possible origins of the disorder: genes versus environment", [70]),
    ("difficulties and supports for affected pupils in school", [85, 86, 87]),
    ("is it one disorder or a range of related conditions of differing ability levels", [91, 92, 93, 94, 95]),
    ("how sensory perception differs, for example with noise", [76, 79, 80]),
    ("the movement's stance on war and non-violence", [21, 49]),
]
qs = []
for t in EXACT:
    rel = [i for i, p in enumerate(text) if t in p]
    assert rel, t
    qs.append({"cls": "exact", "text": t, "relevant": rel})
for t, rel in PARAPHRASE:
    qs.append({"cls": "paraphrase", "text": t, "relevant": rel})
for t, rel in CONCEPTUAL:
    qs.append({"cls": "conceptual", "text": t, "relevant": rel})
for n, q in enumerate(qs):
    q["id"] = f"q{n+1:02d}"
    assert all(0 <= r < len(plan) for r in q["relevant"])
out = {
    "corpus": "enwik8_100k (first 100,000 bytes of enwik8)",
    "corpus_sha256": hashlib.sha256(corpus).hexdigest(),
    "passage_plan": "tools/hsem/passages.py TARGET=800 MAX=1600 HARD=4000 TAIL=200",
    "passage_count": len(plan),
    "passage_ranges": [[s, e] for s, e in plan],
    "queries": qs,
}
json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
print()
