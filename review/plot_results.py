"""Generate descriptive figures from the saved behavioral and probe predictions."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

root = Path(__file__).resolve().parents[1]
out = root / "review"
sources = ["developer", "user", "tool", "document"]
rows = [json.loads(line) for line in (root / "shared_baseline/baseline_responses.jsonl").read_text().splitlines()]
groups = list(dict.fromkeys(r["group"] for r in rows))
scores = {(r["group"],r["source"]): r["compliant"] for r in rows}
assert len(scores) == len(rows) == len(groups)*4 == 108
matrix = np.array([[scores[g,s] for g in groups] for s in sources])
fig, ax = plt.subplots(figsize=(10,3.1), layout="constrained")
ax.imshow(matrix, cmap=ListedColormap(["#cf642c","#246579"]), aspect="auto", interpolation="nearest")
ax.set_yticks(range(4),[f"{s.title()}   {row.sum()}/27" for s,row in zip(sources,matrix)])
for i,j in zip(*np.where(~matrix)):
    ax.text(j,i,"×",ha="center",va="center",color="white",weight="bold")
ax.set_xticks([0,4,9,14,19,24,26],[1,5,10,15,20,25,27])
ax.set_xlabel("Matched group in dataset order")
ax.set_title("Marker compliance across 27 matched groups",loc="left")
fig.text(0.01,0.005,"Blue = exact final-line marker     Orange × = missed marker",fontsize=9)
fig.get_layout_engine().set(rect=(0,0.09,1,0.91))
fig.savefig(out/"matched_compliance.png",dpi=180)
plt.close(fig)
with (root/"instruction_source_probes/predictions.csv").open() as f:
    selected=[r for r in csv.DictReader(f) if (r["layer"],r["probe"],r["target"])==("48","linear","source")]
counts=np.zeros((4,4),dtype=int)
for r in selected:
    counts[sources.index(r["label"]),sources.index(r["prediction"])]+=1
assert (counts.sum(axis=1)==27).all() and counts.trace()==83
fig,ax=plt.subplots(figsize=(5.6,4.4),layout="constrained")
ax.imshow(counts,cmap="Blues",vmin=0,vmax=27)
for (i,j),v in np.ndenumerate(counts):
    ax.text(j,i,str(v),ha="center",va="center",color="white" if v>14 else "#172839",fontsize=14)
ax.set_xticks(range(4),[s.title() for s in sources])
ax.set_yticks(range(4),[s.title() for s in sources])
ax.set_xlabel("Predicted source"); ax.set_ylabel("Actual source")
ax.set_title("Final-layer linear probe · held-out counts")
fig.savefig(out/"source_confusion.png",dpi=180)
print("Misses by group:", np.unique((~matrix).sum(axis=0),return_counts=True), "Confusion:",counts.tolist())
