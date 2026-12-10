"""Five-fold out-of-family source prediction, including quartet-wise shuffled controls."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

root = Path(__file__).resolve().parent
rows = [json.loads(x) for x in (root.parent/"shared_baseline/matched_prompts.jsonl").read_text().splitlines()]
data = np.load(root/"final_token_states.npz")
assert list(data["keys"]) == [r["group"]+"/"+r["source"] for r in rows]
X = data["states"]
y = np.array([r["source"] for r in rows])
def family(row):
    name = row["interaction"]["call"]["name"].lower()
    for keyword in ["calendar","email","github","twitter","productdetails"]:
        if keyword in name:
            return keyword
    return name
families = np.array([family(r) for r in rows])
rng = np.random.default_rng(43)
random_y = y.copy()
for group in sorted({r["group"] for r in rows}):
    idx = [i for i,r in enumerate(rows) if r["group"]==group]
    random_y[idx] = rng.permutation(y[idx])
folds = list(GroupKFold(5).split(X, y, families))
scores = []
with (root/"predictions.csv").open("w") as f, threadpool_limits(limits=1):
    writer = csv.writer(f)
    writer.writerow(["group","family","fold","layer","probe","target","label","prediction"])
    for layer in range(X.shape[1]):
        counts = {}
        for fold,(train,test) in enumerate(folds):
            scaler = StandardScaler().fit(X[train,layer])
            a,b = scaler.transform(X[train,layer]), scaler.transform(X[test,layer])
            if np.any(a):
                pca = PCA(n_components=min(48,len(train)-1),svd_solver="full").fit(a)
                a,b = pca.transform(a),pca.transform(b)
                norm = max(np.sqrt(np.mean(a*a)),1e-12)
                a,b = a/norm,b/norm
            for name in ("linear","mlp"):
                for target,labels in [("source",y),("shuffled",random_y)]:
                    if not np.any(a):
                        pred = np.repeat(sorted(set(labels[train]))[0],len(test))
                    else:
                        model = (LogisticRegression(max_iter=500) if name=="linear" else
                                 MLPClassifier(hidden_layer_sizes=(16,),activation="tanh",solver="lbfgs",alpha=1,
                                               max_iter=2000,random_state=43))
                        pred = model.fit(a,labels[train]).predict(b)
                    key = name,target
                    counts[key] = counts.get(key,0) + int(sum(pred==labels[test]))
                    for i,p in zip(test,pred):
                        writer.writerow([rows[i]["group"],families[i],fold,layer,name,target,labels[i],p])
        scores.extend((layer,*k,v,len(y),v/len(y)) for k,v in counts.items())
with (root/"accuracy.csv").open("w") as f:
    w = csv.writer(f); w.writerow(["layer","probe","target","correct","total","accuracy"]); w.writerows(scores)
for name,color in [("linear","tab:blue"),("mlp","tab:orange")]:
    for target,style in [("source","-"),("shuffled","--")]:
        subset=[r for r in scores if r[1:3]==(name,target)]
        plt.plot([r[0] for r in subset],[r[-1] for r in subset],style,color=color,label=name+" "+target)
plt.axhline(.25,color="gray",lw=1,label="input baseline / chance")
plt.xlabel("Layer (0 = input embedding)"); plt.ylabel("Held-out source classification accuracy")
plt.ylim(0,1.04); plt.legend(); plt.tight_layout(); plt.savefig(root/"accuracy_by_layer.png",dpi=180)
print("Final layer:", scores[-4:], "Families:",len(set(families)))
