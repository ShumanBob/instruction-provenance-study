"""Train on both block orders, using v1's exact token IDs and held-out families."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

out = Path(__file__).resolve().parents[1]
study = out.parents[2]
data_dir = out.parent / "data"
rows = [json.loads(line) for line in (data_dir / "prompts.jsonl").read_text().splitlines()]
groups = {r["group"] for r in rows}
orders = ["user-first", "document-first"]
assert len(groups) == 27 and len(rows) == 108
assert len({(r["group"], r["source"], r["order"]) for r in rows}) == 108
digest = json.loads((study / "model.json").read_text())["shared_baseline_weights"]["digest"]
model = Path(os.environ["MODEL_GGUF"])
with model.open("rb") as stream:
    assert "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest() == digest
with tempfile.TemporaryDirectory() as tmp:
    inp, raw = Path(tmp)/"ids", Path(tmp)/"states"
    inp.write_text("".join(f"{len(r['token_ids'])} " + " ".join(map(str,r["token_ids"]))+"\n" for r in rows))
    subprocess.run([os.environ["STATE_READER"], model, inp, raw], check=True,
                   env=dict(os.environ, P3_LIB=os.environ["LLAMA_LIB"]))
    states = np.fromfile(raw,np.float32).reshape(108,49,3840)
assert np.isfinite(states).all() and np.all(states[:,0] == states[0,0])
features = {"linear_layer48": states[:,48], "format_position": np.array([r["features"] for r in rows])}
labels = np.array([r["source"] for r in rows])
folds = np.array([r["fold"] for r in rows])
families = np.array([r["family"] for r in rows])
predictions = []
with threadpool_limits(limits=1):
    for fold in sorted(set(folds)):
        train, test = folds != fold, folds == fold
        assert set(families[train]).isdisjoint(families[test])
        for name, X in features.items():
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1,max_iter=1000))
            predicted = clf.fit(X[train],labels[train]).predict(X[test])
            for i, pred in zip(np.flatnonzero(test), predicted):
                r = rows[i]
                predictions.append([name,fold,r["group"],r["family"],r["order"],r["source"],pred])
with (out/"results/predictions.csv").open("w") as stream:
    writer = csv.writer(stream,lineterminator="\n")
    writer.writerow(["model","fold","group","family","order","source","prediction"])
    writer.writerows(predictions)
for name in features:
    for order in orders:
        subset = [r for r in predictions if r[0]==name and r[4]==order]
        assert len(subset)==54
        print(name, order, sum(r[-1]==r[-2] for r in subset), "/54")
    pairs = {}
    for m,_,g,_,_,s,p in predictions:
        if m==name:
            pairs.setdefault((g,s),[]).append(s==p)
    print("Both orders correct:",sum(all(pair) for pair in pairs.values()),"/54")
