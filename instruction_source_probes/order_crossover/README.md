# Source and block order

Both versions use the same 27 backgrounds, 108 tokenized prompts, final-layer readout and five task-family folds.

- [V1 — single-order training](v1_single_order/). A held-out order exposed a shortcut. Probe accuracy fell to 20/54 and 21/54 under reversal.
- [V2 — balanced-order training](v2_balanced_order/). Training on both orders gave 42/54 and 46/54 on held-out task families. The formatting baseline also improved, reaching 39/54 and 41/54.

V1 tests transfer to an unseen order. V2 tests new task families under two observed orders and uses twice as many training prompts per fold.

[V3 — nested layer selection](v3_layer_selection/) reached 105/108 with balanced orders and 27/54 in each unseen-order direction.

All three versions use the same [frozen prompts and token IDs](data/prompts.jsonl). Each version directory contains its report, a `scripts/` directory for its runner, and a `results/` directory for predictions and any selection scores.
