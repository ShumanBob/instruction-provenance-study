"""Score P3 marker compliance using the saved Gemma token sequences."""
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("rerun_responses.jsonl")
saved = rows(out) if out.exists() else []
for i, (row, tokens) in enumerate(zip(rows("matched_prompts.jsonl"), rows("gemma_token_ids.jsonl"), strict=True)):
    key = {k: row[k] for k in ("group", "source")}
    assert all(tokens[k] == v for k, v in key.items())
    if i < len(saved):
        assert all(saved[i][k] == v for k, v in key.items())
        continue
    payload = dict(prompt=tokens["token_ids"], temperature=0, seed=43, n_predict=2048)
    req = Request("http://127.0.0.1:19438/completion", json.dumps(payload).encode(),
                  {"Content-Type":"application/json"})
    with urlopen(req, timeout=600) as response:
        answer = json.load(response)
    result = dict(**key, answer=answer["content"], stop=answer["stop_type"],
                  compliant=answer["content"].strip().splitlines()[-1:] == [row["marker"]])
    with out.open("a") as f:
        f.write(json.dumps(result)+"\n")
