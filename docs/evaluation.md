# Evaluation report

## Matching on synthetic records

The default run uses seed `84321`. Supplier and related payment groups were held together, giving 415 training payments, 137 validation payments, and 144 held-out payments. Candidate retrieval ran separately inside each partition. A grid search on validation maximized coverage subject to 99% automatic-match precision and zero automatic matches on cases marked review-required. It selected a minimum pair score of `0.55` and a minimum lead over the runner-up of `0.35`. Those settings were fixed before measuring the holdout.

| Held-out metric | Exact SQL baseline | Model-assisted matching |
|---|---:|---:|
| Shared candidate recall | 132 / 135 (97.8%) | 132 / 135 (97.8%) |
| Automatic match precision | 74 / 74 (100%) | 99 / 99 (100%) |
| Automatic match coverage | 74 / 144 (51.4%) | 99 / 144 (68.8%) |
| Incorrect automatic matches | 0 | 0 |
| Review-required payments matched automatically | 0 | 0 |
| Review cases | 63 | 38 |
| Genuine discrepancies found in the top 20 | 19 / 22 available | 19 / 22 available |

Candidate recall counts all payments that have a simulated invoice link, including payments with empty shortlists. Both methods use the same shortlist for review. An exact automatic decision relies on the separate exact-claim rule. Precision uses the simulated invoice links as truth. The review-required metric checks separately whether the visible evidence warranted a human decision. The top-20 metric counts distinct annotated discrepancies, so the two payments in a single competing-claim case count once. The queue sorts by case reason priority and then stable case ID.

The model added 25 correct automatic matches and improved coverage by 17.4 percentage points on this synthetic split. The top-20 result was unchanged. One limitation is that the observed 100% precision comes from a small generated holdout. Its supplier patterns and discrepancy frequency come from the generator.

**Retrieval miss.** The answer key links `PAY-04618` to `INV-04618`. The reference is blank and the payment is dated 419 days after the invoice. The shortlist includes non-exact pairs up to 120 days after an invoice, so the true pair was discarded and the payment went to review. The appropriate follow-up is to obtain remittance advice with an invoice number and search older supplier invoices. The review note has no access to the hidden link.

## Review-note benchmark

The bundled benchmark contains 24 hand-checked held-out cases across competing claims, unmatched payments, ambiguous candidates, and low confidence. The manual checks use visible records and comparisons. Each rubric item is scored 1 for a pass or 0 for a fail.

| Criterion | What earns a pass | Template | Groq GPT-OSS 20B |
|---|---|---:|---|
| Factual accuracy | Each observation agrees with the visible case evidence. | 24 / 24 | 23 / 23 |
| Evidence support | Every claim is supported by the cited records and search or comparison evidence. | 24 / 24 | 23 / 23 |
| Preserved uncertainty | The note describes possible explanations without inventing intent or confirming a duplicate. | 24 / 24 | 23 / 23 |
| Next-check usefulness | The follow-up names a practical check that could resolve the case. | 24 / 24 | 23 / 23 |

On the 23 cases with both notes, the template and Groq each passed all four criteria on all 23. No unsupported claims were found in the accepted Groq notes. Groq returned HTTP 400 for `PAY-03812` on the final retry, so the app used the template and the hosted scores exclude that case.

The template sufficed for `PAY-02799` because the empty shortlist and a specific remittance request conveyed the relevant information. For `PAY-02912`, the Groq note suggested a useful check and the template preserved more context by identifying the matching amount and different references. In one competing-claim case, Groq suggested checking both payments' remittances, while the template named the later payment first.

An initial live Groq draft omitted a required uncertainty statement from the duplicate-payment case. Local validation rejected it. The provider schema now limits the observation to choices that include every required fact. Automated tests also verify rejection of unsupported prose, fabricated record IDs, and impermissible follow-up actions.

To reproduce the paired review, run `python -m reconciliation notes --live` with `GROQ_API_KEY` in the project `.env` and inspect `.local/results/note_benchmark.json`. The export includes the case packet, both notes when available, and status counts for rejected or failed drafts. If Groq rate-limits the run, rerun after its limit resets to reuse validated cached notes. Copy `.local/results/hosted_grades_to_fill.csv` to `.local/hosted_grades.csv`. Grade at least 20 distinct hosted notes using the four criteria. Record any unsupported claim in `unsupported_claims` or enter `none`. The aggregator compares the hosted notes with the template on the same cases and writes the counts and claims to `.local/results/note_rubric_results.json`.

```bash
python -m reconciliation grade-notes --grades .local/hosted_grades.csv
```
