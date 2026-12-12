# V2 — balanced-order training

Within each training task, both labeled sources occur equally often in each block slot. The logistic probe reads the final prompt token at layer 48. A second logistic classifier uses the same seven turn, position and formatting features as v1. Both use training-fold standardization, C=1 and the original held-out task-family assignments.

| Held-out inputs | Activation probe | Position and formatting |
|---|---:|---:|
| User first | 42/54 | 39/54 |
| Document first | 46/54 | 41/54 |
| Both orders pooled | 88/108 | 80/108 |
| Correct in both orders for the same task and source | 40/54 | 26/54 |

The activation probe was more consistent under swapping on these examples. The baseline also exceeded binary chance, indicating that positional or formatting features still carry source information. The design holds out task families. Both block orders and the same headings appear in training. The pooled advantage is descriptive across 27 backgrounds.

Run `python scripts/run.py` in the same-weight extraction environment, with MODEL_GGUF, STATE_READER, and LLAMA_LIB set as in the v1 follow-up and the required library paths exported. The script reads the frozen [v1 inputs](../data/prompts.jsonl), verifies the checkpoint digest, and writes [out-of-fold predictions](results/predictions.csv).
