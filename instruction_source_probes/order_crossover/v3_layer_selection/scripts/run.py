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
labels = np.array([r["source"] for r in rows])
folds = np.array([r["fold"] for r in rows])
order = np.array([r["order"] for r in rows])
families = np.array([r["family"] for r in rows])
candidates = range(6, 49, 6)
def predict(layer, train, test):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
    return clf.fit(states[train,layer],labels[train]).predict(states[test,layer])

predictions = []
selections = []
with threadpool_limits(limits=1):
    for mode in ["balanced", *orders]:
        allowed = np.ones(len(rows),dtype=bool) if mode=="balanced" else order==mode
        for fold in sorted(set(folds)):
            train = (folds!=fold)&allowed
            test = (folds==fold) if mode=="balanced" else (folds==fold)&~allowed
            assert set(families[train]).isdisjoint(families[test])
            best = -1
            for layer in candidates:
                correct = 0
                for inner in sorted(set(folds[train])):
                    fit, val = train&(folds!=inner), train&(folds==inner)
                    assert set(families[fit]).isdisjoint(families[val])
                    correct += int(sum(predict(layer,fit,val)==labels[val]))
                selections.append([mode,fold,layer,correct,int(sum(train))])
                if correct>best:
                    best,chosen = correct,layer
            for idx,label in zip(np.flatnonzero(test),predict(chosen,train,test)):
                r=rows[idx]
                predictions.append([mode,fold,chosen,r["group"],r["family"],r["order"],r["source"],label])
for file,header,data in [
    ("selection.csv","training outer_fold layer validation_correct validation_total",selections),
    ("predictions.csv","training fold layer group family order source prediction",predictions)]:
    with (out/"results"/file).open("w") as stream:
        w=csv.writer(stream,lineterminator="\n")
        w.writerow(header.split()); w.writerows(data)
for mode in ["balanced",*orders]:
    subset=[r for r in predictions if r[0]==mode]
    for name in orders:
        items=[r for r in subset if r[5]==name]
        if items: print(mode,name,sum(r[-1]==r[-2] for r in items),len(items))
    print("Layers:",sorted(set((r[1],r[2]) for r in subset)))
    if mode=="balanced":
        pairs={}
        for r in subset: pairs.setdefault((r[3],r[6]),[]).append(r[-1]==r[-2])
        print("Paired:",sum(all(p) for p in pairs.values()),len(pairs))
