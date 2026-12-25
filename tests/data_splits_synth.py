"""Synthetic fixtures (Bengali text included) shared by tests/test_data_splits_*.py."""
from __future__ import annotations

import pandas as pd

BN_TOK = "সাভারে ট্রাকের ধাক্কায় তিনজন নিহত".split()


def _ner_df():
    rows = []
    def add(tokens, tags, src, orig, lang="en"):
        rows.append({"tokens": tokens, "tags": tags, "lang": lang, "source": src, "orig_split": orig})
    for i in range(120):                                   # distinct wikiann sentences per original partition
        for src, orig in (("wikiann_train", "train"), ("wikiann_validation", "valid"), ("wikiann_test", "test")):
            if i < 20:
                add([f"{src}{i}", "visited", f"Place{i}"], ["B-PERSON", "O", "B-LOCATION"], src, orig)
    # a sentence present in wikiann_train AND wikiann_test (cross-partition duplicate) + Bengali
    add(["Same", "Sentence", "here"], ["O", "O", "O"], "wikiann_train", "train")
    add(["Same", "Sentence", "here"], ["O", "O", "O"], "wikiann_test", "test")
    add(BN_TOK, ["B-LOCATION", "O", "O", "O", "O"], "wikiann_validation", "valid", "bn")
    add(BN_TOK, ["B-LOCATION", "O", "O", "O", "O"], "wikiann_test", "test", "bn")
    # conflicting labels, both rows in the news domain (free groups)
    add(["Conflict", "token", "row"], ["B-ORG", "O", "O"], "newsintel_silver", "train")
    add(["Conflict", "token", "row"], ["B-PERSON", "O", "O"], "weak_dict", "valid")
    for i in range(200):                                    # news domain
        add([f"news{i}", "বন্যা", "x"], ["O", "B-DISASTER_TYPE", "O"], "newsintel_silver", "train", "bn")
    df = pd.DataFrame(rows)
    return df


def _re_df(n_sent=200, per=5):
    rows = []
    rels = ["NO_RELATION", "LOCATED_IN", "PART_OF", "OCCURRED_ON"]
    for s in range(n_sent):
        text = f"sentence number {s} about " + " ".join(f"tok{s}_{j}" for j in range(15))
        if s % 10 == 0:
            text = f"বন্যায় সাভারে {s} জন ক্ষতিগ্রস্ত হয়েছেন " + " ".join(f"টোকেন{s}{j}" for j in range(15))
        for k in range(per):
            rows.append({"text": text, "head_text": f"H{k}", "tail_text": f"T{k}", "head_type": "LOCATION",
                         "tail_type": "LOCATION", "relation": rels[(s + k) % 4], "marked_text": text,
                         "source": "docred", "orig_split": ["train", "valid", "test"][(s * per + k) % 3]})
    # a near-duplicate sentence (1 token differs) of sentence 1
    t1 = rows[5]["text"].replace("tok1_3", "CHANGED")
    rows.append({**rows[5], "text": t1})
    return pd.DataFrame(rows)


def _ev_df(shared=True):
    rows = []
    for d in range(60):
        part = "train" if d < 40 else ("valid" if d < 50 else "test")
        for k in range(3):
            sent = f"document {d} sentence {k} " + " ".join(f"u{d}_{k}_{j}" for j in range(8))
            rows.append({"document_id": f"doc{d}", "target_type": "EVENT", "target": "flood", "target_description": "x",
                         "event_type": "disaster", "sentence": sent, "sentence_index": k, "label": k % 2,
                         "language": "en", "source": "newsintel", "orig_split": part})
    if shared:
        common = "this long boilerplate sentence appears in several different documents of the corpus"
        for d in (1, 45, 55):
            rows.append({"document_id": f"doc{d}", "target_type": "EVENT", "target": "flood", "target_description": "x",
                         "event_type": "disaster", "sentence": common, "sentence_index": 9, "label": 0,
                         "language": "en", "source": "newsintel", "orig_split": "train" if d == 1 else ("valid" if d == 45 else "test")})
    return pd.DataFrame(rows)


def _art_df(n=400):
    rows = []
    combos = ["no_event", "accident", "crime", "disaster"]
    for i in range(n):
        txt = f"সংবাদ {i} " + " ".join(f"শব্দ{i}x{j}" for j in range(30))
        rows.append({"article_id": f"bdnews24__h{i}", "text": txt, "language": "bn" if i % 2 else "en",
                     "combo": combos[i % 4], "suffix": f"h{i}", "incidents": []})
    rows[11]["text"] = rows[10]["text"]                                  # exact duplicate
    rows[21]["text"] = rows[20]["text"].replace("শব্দ20x3", "বদল")     # near duplicate
    rows[31]["article_id"], rows[31]["suffix"] = "kaggle__h30", "h30"    # same suffix, other prefix
    rows[41]["incidents"] = rows[40]["incidents"] = ["accident|x|gid_1|2020-01-01"]   # same incident
    rows[51]["incidents"] = ["accident|x|gid_1|2020-01-01"]
    return pd.DataFrame(rows)


