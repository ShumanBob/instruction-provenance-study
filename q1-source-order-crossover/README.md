# Question 1 — Does source decoding survive an order reversal?

Gemma 3 12B Q4_K_M, 36 layers on GPU. Each of 27 tasks contributes two marker sources crossed with two block orders. Both labeled blocks occupy one user turn. The rerun rebuilt the prompt text and reused the saved token IDs and prefix offsets. Five folds hold out entire task families. Each cell has 27 user and 27 document labels. Chance is 27/54.

Both classifiers use standardized logistic regression fitted on training rows only. The probe reads layer 48 at the final prompt token. The baseline sees turn number, block slot, token offset, remaining length, fractional offset, preceding newline count and column. It cannot read the headings.

| Train | Test | Probe | Position and formatting |
|---|---|---:|---:|
| user-first | user-first | 51/54 (94.4%) | 54/54 (100.0%) |
| user-first | document-first | 20/54 (37.0%) | 1/54 (1.9%) |
| document-first | user-first | 21/54 (38.9%) | 0/54 (0.0%) |
| document-first | document-first | 46/54 (85.2%) | 54/54 (100.0%) |

4 of 432 predictions differed from the saved V1 run.

Both reversed orders scored below the 50% chance benchmark. The probe outperformed the formatting baseline under reversal, but the result supports only source placement decoding within the tested rendering. Source and block slot coincide during training, so these results cannot establish that the probe relies exclusively on position. Both reversal scores match V1. The document-first same-order score was 46/54 here versus 48/54 in V1.

## Reproduce the scores

From the repository root, use Python 3.11 or newer in a virtual environment. The default run uses the included final-layer vectors in [prompt order](../instruction_source_probes/order_crossover/data/prompts.jsonl) and needs no GPU or model download.

```sh
python -m pip install -r instruction_source_probes/requirements.txt
python q1-source-order-crossover/run.py
python q1-source-order-crossover/report.py
```

The first script rewrites predictions.csv. The second prints the scores and compares all 432 predictions with [V1](../instruction_source_probes/order_crossover/v1_single_order/).

For fresh extraction, follow the [reader build instructions](../instruction_source_probes/README.md#extract-the-activations-again) through compilation. This replication used 36 GPU layers, so set mp.n_gpu_layers to 36 in a local copy of read_states.c before compiling to match the run. Keep MODEL_GGUF, LLAMA_LIB and the library paths configured. From the repository root, run the following to replace final_layer.npy and predictions.csv.

```sh
export STATE_READER="$PWD/instruction_source_probes/read_states"
Q1_USE_CACHE=0 python q1-source-order-crossover/run.py
python q1-source-order-crossover/report.py
```
