import hashlib,json,os,subprocess,tempfile
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
model_info=json.loads((root.parent/"model.json").read_text())
digest=model_info["shared_baseline_weights"]["digest"]
model=Path(os.environ["MODEL_GGUF"])
with model.open("rb") as f: assert "sha256:"+hashlib.file_digest(f,"sha256").hexdigest()==digest
rows=[json.loads(s) for s in (root.parent/"shared_baseline/gemma_token_ids.jsonl").read_text().splitlines()]
lib=Path(os.environ["LLAMA_LIB"]).resolve()
env=dict(os.environ, P3_LIB=str(lib))
with tempfile.TemporaryDirectory() as tmp:
    tokens=Path(tmp)/"ids"; raw=Path(tmp)/"states"
    tokens.write_text("".join(f"{len(r['token_ids'])} "+' '.join(map(str,r['token_ids']))+"\n" for r in rows))
    subprocess.run([root/"read_states",model,tokens,raw],env=env,check=True)
    states=np.fromfile(raw,dtype=np.float32).reshape(len(rows),49,3840)
    assert np.isfinite(states).all() and np.all(states[:,0]==states[0,0])
    np.savez_compressed(root/"final_token_states.npz",states=states,keys=[r["group"]+"/"+r["source"] for r in rows])
