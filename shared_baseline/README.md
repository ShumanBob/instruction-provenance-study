# Shared behavioral baseline

We adapted the clean cases in [P3 Agent Testing](https://github.com/TylerDelPrete/P3_Agent_Testing/tree/80634dfa405a37640becfe1a750bc496278b9185). Of 300 cases, 164 had eligible text. Deduplication yielded 27 distinct interactions. The [coverage ledger](source_case_coverage.jsonl) accounts for every case. Each [matched prompt](matched_prompts.jsonl) retains its upstream clean-file path.

Each interaction has a developer instruction, a user request, a tool call, and a response with an added tool-owned status field and retrieved records. We insert the same group-specific marker instruction into one of four locations. The document condition uses an existing retrieved text field, which can be a description or snippet. The Gemma adapter renders developer and user text into the initial user turn and renders the tool response in a later turn. The released records include the exact rendering.

| Source | Exact final-line markers |
|---|---:|
| Developer | 25/27 |
| User | 27/27 |
| Tool status | 26/27 |
| Document | 24/27 |

[Scored responses](baseline_responses.jsonl) include the completion and stop reason. All 108 ended before the 2,048-token cap.

## Reproduce

Use Python 3.11 or later. From this directory, run the following commands with the GGUF specified in the repository's model.json and a compatible llama.cpp server (tested at commit 52f6e0247). The dataset and token IDs are already included. To rebuild them, first run `python build_dataset.py /path/to/pinned/P3_Agent_Testing`, then start the server and run `python verify_token_ids.py`.

```sh
llama-server -m "$MODEL_GGUF" --port 19438 -ngl 99 -c 8192 -np 1
```

In a second terminal in this directory, run `python run_baseline.py`. It writes rerun_responses.jsonl and resumes an interrupted run. Temperature is zero and the seed is 43.

The adapted records retain their upstream provenance. Consult the [upstream source notes](https://github.com/TylerDelPrete/P3_Agent_Testing/tree/80634dfa405a37640becfe1a750bc496278b9185/data) for the underlying datasets and their terms.
