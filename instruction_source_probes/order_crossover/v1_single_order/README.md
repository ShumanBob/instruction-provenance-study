# Order crossover

Each of 27 backgrounds has four variants crossing marker source (user request or retrieved document) with labeled block order. The same two text blocks appear in one serialized user turn following fixed lookup context. Only the selected block contains the task-specific instruction. The final prompt token, model digest, task families, and five fold assignments match the original analysis.

Each logistic classifier trains on one order and predicts on held-out families, scored separately for each test order. The probe uses standardized final-layer activations. The baseline uses turn number, block slot, tokenized prefix length, remaining length, fractional offset, preceding line count, and column. Turn and column are constant here. Neither classifier receives the source label as an input feature. The baseline has no access to heading words. Each cell contains 54 balanced predictions (chance 27/54).

| Training order | Test order | Activation probe | Position and formatting |
|---|---|---:|---:|
| User first | User first | 51/54 | 54/54 |
| User first | Document first | 20/54 | 1/54 |
| Document first | Document first | 48/54 | 54/54 |
| Document first | User first | 21/54 | 0/54 |

Both order reversals reduce probe accuracy below chance. The original four-source accuracy supports decoding placement within a fixed rendering. This two-source follow-up does not establish order-invariant source decoding. It evaluates one layer, and source and slot are perfectly associated within each training order.

To reproduce, start the pinned llama-server tokenizer on localhost port 19439. Use the parent probe extraction environment and set STATE_READER to the compiled reader executable. Run scripts/crossover.py. The script writes the exact inputs and out-of-fold predictions.
