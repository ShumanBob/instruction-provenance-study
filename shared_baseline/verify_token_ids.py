"""Run beside matched_prompts.jsonl with the Gemma llama-server on port 19438."""
import json
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

groups = defaultdict(set)
out = []
for line in Path("matched_prompts.jsonl").read_text().splitlines():
    row = json.loads(line)
    payload = {"content":row["rendered_prompt"], "add_special":True, "parse_special":True}
    req = Request("http://127.0.0.1:19438/tokenize", json.dumps(payload).encode(), {"Content-Type":"application/json"})
    with urlopen(req) as response:
        ids = json.load(response)["tokens"]
    groups[row["group"]].add(tuple(ids))
    out.append(dict(group=row["group"], source=row["source"], token_ids=ids))
assert all(len(values)==4 for values in groups.values())
Path("gemma_token_ids.jsonl").write_text("".join(json.dumps(row)+"\n" for row in out))
print(len(groups),len(out))
