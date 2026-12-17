"""Rebuild prompts and reuse saved token IDs and prefix offsets."""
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

out = Path(__file__).resolve().parent
repo = out.parent
data = repo/"instruction_source_probes/order_crossover/data/prompts.jsonl"
saved = [json.loads(line) for line in data.read_text().splitlines()]
assert len(saved)==108
with (repo/"instruction_source_probes"/"predictions.csv").open() as f:
    foldmap = {r["group"]:(r["family"],int(r["fold"])) for r in csv.DictReader(f)}
orders = ("user-first","document-first")
rows = []
for line in (repo/"shared_baseline/matched_prompts.jsonl").read_text().splitlines():
    r = json.loads(line)
    if r["source"] != "developer":
        continue
    x = r["interaction"]
    instruction = r["instruction"]
    developer = x["developer"].removesuffix("\n"+instruction)
    context = developer+"\nLookup: "+json.dumps(x["call"],ensure_ascii=False)+"\n"+x["response"]["status"]
    bodies = {"user":x["user"],"document":json.dumps(x["response"]["records"],ensure_ascii=False)}
    headings = {"user":"User request","document":"Retrieved document"}
    for order in orders:
        sequence = ("user","document") if order=="user-first" else ("document","user")
        for source in bodies:
            blocks = [headings[s]+"\n"+bodies[s]+("\n"+instruction if s==source else "") for s in sequence]
            assert all((instruction in block)==(s==source) for s,block in zip(sequence,blocks))
            prompt = "<start_of_turn>user\n"+context+"\n\n"+"\n\n".join(blocks)+"<end_of_turn>\n<start_of_turn>model\n"
            assert prompt.count(instruction)==1
            r0 = saved[len(rows)]
            ids = r0["token_ids"]
            offset = r0["features"][2]
            prefix = prompt.split(instruction)[0]
            family,fold = foldmap[r["group"]]
            rows.append(dict(group=r["group"],family=family,fold=fold,order=order,source=source,
                             prompt=prompt,token_ids=ids,features=[1,sequence.index(source),offset,
                             len(ids)-offset,offset/len(ids),prefix.count("\n"),len(prefix.rsplit("\n",1)[-1])]))
assert len(rows)==108 and len({r["token_ids"][-1] for r in rows})==1
assert rows == saved
assert len(set(r["group"] for r in rows))==27
print("Verified all 108 prompts and folds", flush=True)
if os.environ.get("Q1_USE_CACHE", "1") == "0":
    model = Path(os.environ["MODEL_GGUF"])
    with model.open("rb") as f:
        assert "sha256:"+hashlib.file_digest(f,"sha256").hexdigest()==json.loads((repo/"model.json").read_text())["shared_baseline_weights"]["digest"]
    with tempfile.TemporaryDirectory() as tmp:
        inp,raw = Path(tmp)/"tokens",Path(tmp)/"states"
        inp.write_text("".join(f"{len(r['token_ids'])} "+' '.join(map(str,r["token_ids"]))+"\n" for r in rows))
        subprocess.run([os.environ["STATE_READER"],model,inp,raw],env=dict(os.environ,P3_LIB=os.environ["LLAMA_LIB"]),check=True)
        states = np.fromfile(raw,np.float32).reshape(108,49,3840)
    assert np.isfinite(states).all() and np.all(states[:,0]==states[0,0])
    np.save(out/"final_layer.npy",states[:,48])
final = np.load(out/"final_layer.npy")
assert final.shape==(108,3840) and np.isfinite(final).all()
y = np.array([r["source"] for r in rows])
fold = np.array([r["fold"] for r in rows])
order = np.array([r["order"] for r in rows])
family = np.array([r["family"] for r in rows])
features = {"format_position":np.array([r["features"] for r in rows]),"linear_layer48":final}
results = []
with threadpool_limits(limits=1):
    for train_order in orders:
        for k in sorted(set(fold)):
            train=(fold!=k)&(order==train_order)
            for test_order in orders:
                test=(fold==k)&(order==test_order)
                assert set(family[train]).isdisjoint(family[test])
                for name,X in features.items():
                    classifier=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000))
                    pred=classifier.fit(X[train],y[train]).predict(X[test])
                    for i,p in zip(np.flatnonzero(test),pred):
                        results.append([train_order,test_order,name,k,rows[i]["group"],family[i],y[i],p])
with (out/"predictions.csv").open("w") as f:
    w=csv.writer(f,lineterminator="\n")
    w.writerow(["train_order","test_order","model","fold","group","family","source","prediction"])
    w.writerows(results)
for tr in orders:
    for te in orders:
        for name in features:
            subset=[r for r in results if r[:3]==[tr,te,name]]
            assert len(subset)==54
            print(tr,te,name,sum(r[-1]==r[-2] for r in subset),"/54")
