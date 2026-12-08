Act as my senior data scientist, Python engineer, and mentor. Help me build an Invoice Reconciliation and Review Assistant as a finance data science project for my CV. I want to understand the decisions well enough to defend them in an interview.

Start by presenting the proposed architecture, the first five test cases, the milestones, and the main trade-offs. Wait for my approval before creating files, installing dependencies, or making API calls. Once I approve, work through the milestones and verify each one.

## 1. Project objective

Build a working application that helps an accountant answer two questions:

1. Which bank payments can be matched reliably to supplier invoices?
2. Which cases need human review, why were they flagged, and what evidence would resolve the uncertainty?

The project is an independent portfolio demonstration inspired by Fidorn’s publicly described accounting workflows. Use synthetic records and an original, clearly labeled demonstration review guide. Describe the results as performance on synthetic data.

## 2. Technology stack

- Python for the application, data generation, matching pipeline, and evaluation.
- pandas for CSV ingestion, data cleaning, and normalization.
- DuckDB and SQL for local storage, candidate retrieval, matching rules, and evaluation queries.
- RapidFuzz for supplier-name and invoice-reference similarity.
- scikit-learn for a logistic regression matching model and evaluation.
- The OpenAI Python SDK and Responses API for generating reviewer notes. Start with GPT-5.4 mini, with the model ID configurable through an environment variable.
- Pydantic for the structured LLM response schema.
- Streamlit for the interactive review queue and case detail screen.
- pytest for automated tests.
- Git, a dependency file, a `.gitignore`, and a README for reproducibility. Keep API keys out of source control.

Use a fixed Python workflow. SQL retrieves exact case records, and the application passes a short review guide directly to the LLM. Version one needs neither an autonomous agent nor LangGraph, embeddings, or a vector database. Document retrieval with citations is a potential extension if the project later gains multiple policy manuals.

## 3. Start with five hand-designed cases

Before generating a larger dataset, create two small CSVs and a separate answer key. For each case, specify the visible evidence, expected system action, and ideal reviewer note.

1. Exact match. One payment and one invoice agree on supplier, currency, amount, and reference.
2. Mistyped reference. The payment reference has a small typo, but the supplier, amount, and dates support one plausible invoice.
3. Possible duplicate payment. Two £4,800 payments reference the same invoice. A second £4,800 invoice exists for that supplier. The visible records support both a duplicate-payment explanation and an incorrect-reference explanation. The expected action is to request remittance advice.
4. Legitimate recurring payments. Two £4,800 invoices from the same supplier each have a payment with the correct distinct reference. The expected result is two valid matches.
5. Unmatched payment. A payment has no plausible invoice in the supplied records. The reviewer should be able to see what was searched and what evidence is missing.

Cases 3 and 4 are the centerpiece of the demo. They should look similar enough to expose the weakness of a rule that flags every repeated amount.

## 4. Build the data pipeline

Generate reproducible synthetic invoice and payment records using a fixed random seed. Start with one currency and full invoice payments. Document partial payments, multi-invoice payments, and credit notes as outside the initial scope.

Include stable record IDs, supplier names, invoice and payment references, dates, currency, and amounts. Store monetary amounts as integer minor units or exact decimals. Preserve raw source values alongside normalized values so a reviewer can inspect what changed.

Introduce realistic variation such as supplier aliases, reference typos, recurring amounts, missing references, and posting delays. Keep the hidden answer key separate from every input available to the matching system and LLM. Record both the simulated truth and what a reviewer can reasonably conclude from the visible evidence.

## 5. Build and evaluate the matching system

Start with an exact-match SQL baseline. Accept only unique, conflict-free matches. If two payments claim one invoice, surface the conflict before automatically accepting either payment.

Next, create a candidate shortlist for each payment. Measure how often the correct invoice reaches the shortlist. A scoring model cannot recover a match that retrieval discarded.

Train a logistic regression model to score candidate pairs using interpretable features such as amount difference, supplier-name similarity, reference similarity, and date difference. Compare the top two candidate scores so the system can recognize ambiguity. Choose acceptance thresholds on validation data, then evaluate once on held-out cases. Keep related payments and invoices together when splitting the data.

Report:
- Candidate recall: how often the true invoice appeared on the shortlist.
- Auto-match precision: the proportion of automatically accepted matches that were correct.
- Auto-match coverage: the proportion of all payments automatically matched.
- Review quality: how many genuine discrepancies appeared in the top 20 flagged cases, alongside the total number available to find.
- Failure examples: at least one wrong match or missed match, why it happened, and what evidence could have helped.

Compare the baseline and model on the same held-out cases. Report the measured outcome even if the baseline performs better.

## 6. Use the LLM to draft evidence-based review notes

For each flagged case, Python should assemble a compact evidence packet containing the relevant source rows, computed comparisons, reason for the flag, and applicable review instruction. Keep arithmetic and matching decisions in Python and SQL.

Ask the LLM for three structured fields:
- `observation`: what the supplied records establish and what remains uncertain.
- `evidence_ids`: the exact invoice and payment IDs supporting the observation.
- `next_check`: one specific action an accountant can take to resolve the case.

An expected note for the ambiguous example would be:

“PAY-31 and PAY-44 both reference INV-1042. The same supplier has another £4,800 invoice, INV-1088, with no linked payment. Check the remittance advice for PAY-44 to establish which invoice it was intended to settle.”

Validate the output schema and verify that every cited ID belongs to the case. Preserve the distinction between a possible duplicate and a confirmed duplicate. Cache notes against the evidence, prompt version, and model so refreshing Streamlit does not trigger another API call. If the API key is absent or a request fails, the application should remain usable with a clearly labeled template-generated note.

Evaluate the LLM against that template on at least 20 hand-checked cases. Score factual accuracy, support for each claim, preservation of uncertainty, and usefulness of the next check. Include examples where the template is sufficient and identify any unsupported claims the LLM produces.

## 7. Build the reviewer interface

Create a Streamlit app with:
- A summary showing total payments, automatic matches, and cases awaiting review.
- A review queue with the reason each case was flagged.
- A case view showing original invoice and payment records side by side, matching evidence, and the reviewer note.
- Actions to confirm a match, dismiss a flag, or request evidence. Save the reviewer’s decision separately from the original prediction and source records.

Make the five hand-designed cases easy to find so someone can understand the project in a three-minute demo.

## 8. Test and package the project

Use pytest to cover normalization, exact matching, duplicate conflicts, legitimate recurring payments, invalid LLM evidence IDs, and operation without an API key. Verify that training and test cases stay separate and that the answer key never becomes a model feature.

Deliver:
1. A runnable repository with sample data and clear setup instructions.
2. Commands to generate data, run the pipeline, evaluate results, run tests, and launch the app.
3. A short evaluation report comparing exact matching with the trained model and template notes with LLM notes.
4. A README covering the business problem, architecture, dataset, measured results, limitations, and one instructive failure.
5. A three-minute demo walkthrough and one CV bullet based on actual measured results.

The first milestone after approval is small: two CSVs, five cases, an answer key, and a SQL baseline that correctly distinguishes legitimate recurring payments from a possible duplicate. Build outward from that working example.