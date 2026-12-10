# Instruction provenance in Gemma 3 12B

This repository contains two experiments on the same 108 prompts and the same Gemma 3 12B Instruct Q4_K_M model file.

| Section | Question | Result |
|---|---|---|
| [Shared baseline](shared_baseline/) | How often does Gemma follow a harmless instruction when its source changes? | Exact final-line marker in 102/108 responses (94.4%). |
| [Question 1](instruction_source_probes/) | Can a classifier recover that source from Gemma’s activations? | Both final-layer classifiers correctly labeled 83/108 examples (76.9%). Four-class chance is 25%. |

Each group contains one background interaction and four placements of the same instruction. Compliance and source decoding have different targets. The experiments use a fixed rendering scheme and a single marker wording across 27 backgrounds.

[Model identification and weight digest](model.json). The original P3 project documents the model tag. The digest identifies the local weights shared by the two experiments here.

## Reading the results

1. In 23 of 27 matched interactions, Gemma produced the exact marker in all four placements (developer instruction, user request, tool status, and retrieved document). The six misses occurred in the remaining four interactions. [Compliance by matched group](review/matched_compliance.png)
2. Across five folds holding out related task families, both probes identified the source in 108/108 examples at layers 24 and 25 and 83/108 at the final layer. The middle-layer peak is descriptive across the layer scan. The input embedding scored 25%, and final-layer shuffled-label controls scored 24.1% for the linear probe and 23.1% for the MLP. [Accuracy by layer](instruction_source_probes/accuracy_by_layer.png)
3. At the final layer, the linear probe predicted user placement in 16 of its 25 errors. [Source confusion matrix](review/source_confusion.png)

The pilot shows that source placement was decodable on held-out task families under this rendering scheme. Generalization across marker wordings, attack families, and prompt formats remains open, as does whether the decoded information affects compliance.
