# Question 1 — Is instruction source encoded in the activations?

We read the last prompt token before generation for all 108 examples. This token has the same ID in every input. At each of 49 readouts (input embedding and 48 transformer layers), we trained a linear classifier and a 16-unit tanh MLP. The final readout includes the model’s final normalization.

Five-fold grouped cross-validation holds out related tools together across ten task families. Standardization and PCA are fit on training folds only. For the control task we permute the four source labels within each quartet using a fixed seed. All examples in a quartet share a fold.

| Readout | Linear | MLP |
|---|---:|---:|
| Input embedding | 25.0% | 25.0% |
| Final layer | 83/108 (76.9%) | 83/108 (76.9%) |
| Final layer, shuffled labels | 26/108 (24.1%) | 25/108 (23.1%) |

![Held-out accuracy by layer](accuracy_by_layer.png)

[Layer scores](accuracy.csv) and [held-out predictions](predictions.csv) include the controls. This is a pilot with one instruction wording and one renderer. The task-family split tests generalization across backgrounds. Generalization across attack families, marker wordings, and renderers remains open. Three MLP fits reached their iteration limit.

## Reproduce the analysis

Install the analysis dependencies with `python -m pip install -r requirements.txt` from this directory. The per-layer scores, predictions, and figure are included. To refit the probes, generate the activation cache using the instructions below, or place an existing same-weight `final_token_states.npz` in this directory and run `python probe.py`.

## Extract the activations again

Use Python 3.11 or later and Linux. Set MODEL_GGUF to the baseline file, LLAMA_SRC to the llama.cpp source checkout at 52f6e0247, and LLAMA_LIB to its compatible shared library directory. For the Ollama CUDA runtime, also include its CUDA library directory in LD_LIBRARY_PATH and set GGML_BACKEND_PATH to its libggml-cuda.so. Extraction checks the weight hash, reads the shared token IDs, and verifies all 49 tensors for each example.

```sh
export LD_LIBRARY_PATH="$LLAMA_LIB:${LD_LIBRARY_PATH:-}"
cc read_states.c -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" -L"$LLAMA_LIB" -lllama -lggml -lggml-base -o read_states
python extract.py
python probe.py
```

The [order crossover](order_crossover/) found that final-layer user/document decoding fell below binary chance when the two blocks exchanged positions.
