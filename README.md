## Run locally

Use Python 3.12 and run these commands from the repository root. The demo, matching pipeline, and template notes work without an API key.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m reconciliation demo
python -m pytest -q
python -m streamlit run app.py
```

Open `http://127.0.0.1:8501`. The dashboard opens on the five bundled cases. Generated data and saved model predictions become available in the **Dataset** selector after running the pipeline.

The dashboard charts invoice and payment volume, matching outcomes, issue types, and Groq draft coverage for the selected dataset. A review case stays open while evidence is requested or only some of its payments are confirmed. The Groq counts come from validated cached notes for the current evidence and model. Reviewer decisions determine which issues are resolved.

```bash
python -m reconciliation generate
python -m reconciliation pipeline
python -m reconciliation evaluate
python -m reconciliation notes
```

The generator writes the source CSVs, split manifest, and separate answer key under `.local/generated/`. The pipeline writes a DuckDB database, source-bound JSON predictions, and held-out metrics under `.local/results/`. Reviewer decisions and cached notes use separate SQLite files under `.local/`. All of this runtime state is Git-ignored.

## Architecture

```mermaid
flowchart LR
    A[Invoice and payment CSVs] --> B[pandas normalization]
    B --> C[DuckDB exact claims and shortlist]
    C --> D[Exact rules and logistic regression]
    D --> E[Streamlit dashboard and review queue]
    E --> F[Validated review notes]
    E --> G[SQLite decision log]
```

- **Source and matching.** pandas retains original values alongside normalized columns. Amounts are integer pence. DuckDB SQL checks reference claims across the batch before accepting exact matches and retrieves pairs within currency, amount, and date bounds. RapidFuzz scores text similarity. The exact baseline accepts only amount-equal claims that are unique on both sides.
- **Scoring.** Logistic regression scores the shortlisted pairs. Inputs include amount difference, supplier and reference similarity, date difference, and reference indicators. A minimum score, a minimum lead over the runner-up, and a second invoice contention check govern automatic acceptance. A score measures pair fit under the synthetic training distribution.
- **Review.** The app shows original source rows, normalized values, candidate comparisons, the reason for the flag, and the note. A reviewer can confirm an eligible match, request evidence, or dismiss a flag. Multi-payment cases stay open after a partial confirmation. Reviewer decisions and automatic predictions are recorded separately.

## Data and scope

The five bundled fixtures cover an exact match, a reference typo, an apparent duplicate, legitimate recurring payments, and an unmatched payment. The two £4,800 scenarios share the same timing pattern. The competing case shows both payments and both supplier invoices. The recurring case resolves because each payment cites a different invoice. The separate answer key records the visible evidence, simulated links, expected decisions, and ideal notes.

The default evaluation dataset uses seed `84321` and has 720 invoices and 696 payments across 72 synthetic supplier groups. It includes supplier aliases, mistyped or missing references, recurring amounts, competing claims, missing invoices, and long posting delays. The supplier-group split keeps related rows together. Training labels and evaluation truth come from a separate file. Candidate retrieval, model features, and hosted note evidence use source-derived values.

Version one covers GBP and one full payment per invoice. Partial payments, multi-invoice allocations, credit notes, cross-currency settlements, and live ledger integrations are out of scope. The Streamlit app binds to loopback and is intended for a synthetic, local, single-user demo. It has no deployment authentication.

## Review note security

The system prompt explicitly says **“Do not give any false information. Do not hallucinate.”** Python builds the permitted facts and follow-up checks from the case. The hosted model selects and orders those facts and chooses a permitted check. Pydantic and local validation enforce the schema, exact evidence IDs, required uncertainty, and approved wording. Rejected or unavailable drafts fall back to the template. The model has no tools, database access, or authority to match payments.

Hosted drafting requires an explicit button click or the `--live` flag. The case packet contains exact synthetic IDs, dates, integer amounts, currency, comparisons, and tokens for supplier and reference relationships. The raw supplier and reference fields, the answer key, and other cases stay local. The app sends requests to the official Groq endpoint with inherited proxies and redirects disabled. Cache entries are keyed by provider, model, evidence, guide, and prompt version. Reloading the app can reuse an existing validated note. [Groq Responses API](https://console.groq.com/docs/responses-api) · [Groq data controls](https://console.groq.com/docs/your-data)

Add `GROQ_API_KEY` to `.env` in the project root to enable hosted drafting. Git ignores this file. `GROQ_MODEL` defaults to `openai/gpt-oss-20b`. If you override it, choose a model that supports strict structured output. Settings exported in the launching process take precedence. [Supported Groq models](https://console.groq.com/docs/structured-outputs#supported-models)

```dotenv
GROQ_API_KEY=your_groq_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

Select **Draft note with Groq** in a review case or run the live note benchmark from the project root.

```bash
python -m reconciliation notes --live
```

## Measured results

On **144 held-out synthetic payments**, the exact baseline correctly auto-matched **74 (51.4%)** and the model-assisted pipeline correctly auto-matched **99 (68.8%)**. Both had zero wrong automatic matches on this split. The shared shortlist retrieved **132 of 135** true links. Both placed **19 of 22** genuine discrepancies in the top 20 review cases.

One miss was `PAY-04618`. It arrived 419 days after `INV-04618` and had a blank reference. The 120-day retrieval window excluded the invoice before scoring. Remittance advice with the invoice number would let a reviewer extend the search to older invoices.

The template passed all four rubric checks on 24 hand-checked cases. Groq and the template passed all four checks on the 23 cases with both notes. One Groq request failed and the app used the template. [Evaluation report](docs/evaluation.md)

## Three-minute walkthrough

1. **0:00–0:35.** Choose **Five demo cases** under **Dataset** and **Demo walkthrough** under **View**. Point out the three automatic matches. Select **Exact match** and show the agreeing source fields.
2. **0:35–1:35.** Open **Possible duplicate payment**. Show that `PAY-31` and `PAY-44` both cite `INV-1042` and that `INV-1088` is a second £4,800 invoice. Read the next check and save **Request evidence**. Select **Legitimate recurring payments** and show the distinct references that allow both automatic matches.
3. **1:35–2:20.** Inspect **Mistyped reference** and **Unmatched payment**. Show the reference comparison, the search scope for the unmatched case, and the template note.
4. **2:20–3:00.** Show the exact-versus-model results and explain the 419-day miss. Point out that retrieval recall measures whether the model ever had the chance to score the correct invoice.

## CV bullet

- Built a Python, DuckDB and Streamlit invoice reconciliation assistant that raised automatic match coverage from 51.4% to 68.8%, with zero incorrect automatic matches across 144 held-out synthetic payments.
