"""Streamlit reviewer workspace for synthetic invoice reconciliation."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st

from reconciliation.dashboard import show_dashboard
from reconciliation.matching import REASON_LABELS, ReviewCase, RunResult, exact_match, read_records
from reconciliation.notes import build_evidence, cached_review_case_ids, get_review_note, llm_is_configured
from reconciliation.reviewer import ACTION_LABELS, RESOLVED_STATUSES, DecisionStore, ReviewDecision, review_status


PROJECT_DIR = Path(__file__).resolve().parent
DEMO_DIR = PROJECT_DIR / "data" / "demo"
DEMO_CASES = {
    "Exact match": ("PAY-10",),
    "Mistyped reference": ("PAY-20",),
    "Possible duplicate payment": ("PAY-31", "PAY-44"),
    "Legitimate recurring payments": ("PAY-51", "PAY-52"),
    "Unmatched payment": ("PAY-60",),
}
PAYMENT_COLUMNS = {
    "payment_id": "Payment ID",
    "supplier_name": "Supplier",
    "payment_reference": "Reference",
    "payment_date": "Payment date",
    "currency": "Currency",
    "amount_minor": "Amount (pence)",
}
INVOICE_COLUMNS = {
    "invoice_id": "Invoice ID",
    "supplier_name": "Supplier",
    "invoice_reference": "Reference",
    "invoice_date": "Invoice date",
    "currency": "Currency",
    "amount_minor": "Amount (pence)",
}
NORMALIZED_COLUMNS = {
    "supplier_norm": "Normalized supplier",
    "reference_norm": "Normalized reference",
    "date_norm": "Normalized date",
    "currency_norm": "Normalized currency",
    "amount_minor_norm": "Normalized amount (pence)",
}
EVIDENCE_COLUMNS = {
    "payment_id": "Payment ID",
    "invoice_id": "Invoice ID",
    "amount_diff_minor": "Amount difference (pence)",
    "supplier_similarity": "Supplier similarity (/100)",
    "reference_similarity": "Reference similarity (/100)",
    "date_diff_days": "Date difference (days)",
    "reference_exact": "Exact reference",
    "rank": "Model rank",
    "score": "Model score",
}


@st.cache_data(show_spinner=False, max_entries=6)
def load_source(
    data_dir: Path,
    model_artifacts: Path | None,
    source_version: tuple[tuple[str, int, int], ...],
) -> tuple[pd.DataFrame, pd.DataFrame, RunResult, str]:
    invoices, payments = read_records(data_dir / "invoices.csv", data_dir / "payments.csv")
    if model_artifacts is None:
        run = exact_match(invoices, payments)
    else:
        from reconciliation.pipeline import load_model_run

        run = load_model_run(data_dir, model_artifacts)

    digest = hashlib.sha256()
    for frame, columns in ((payments, PAYMENT_COLUMNS), (invoices, INVOICE_COLUMNS)):
        record_id = next(iter(columns))
        digest.update(frame[list(columns)].sort_values(record_id).to_csv(index=False).encode())
    predictions = {"accepted": run.accepted, "cases": [asdict(case) for case in run.cases]}
    digest.update(json.dumps(predictions, sort_keys=True).encode())
    return invoices, payments, run, digest.hexdigest()


def _source_version(data_dir: Path, artifact_dir: Path | None) -> tuple[tuple[str, int, int], ...]:
    paths = [data_dir / "invoices.csv", data_dir / "payments.csv"]
    if artifact_dir is not None:
        paths.extend(sorted(artifact_dir.glob("model_run*")))
    versions = []
    for path in paths:
        details = path.stat()
        versions.append((path.name, details.st_mtime_ns, details.st_size))
    return tuple(versions)


def _show_records_and_comparisons(
    payment_ids: tuple[str, ...],
    invoice_ids: tuple[str, ...],
    payments: pd.DataFrame,
    invoices: pd.DataFrame,
    run: RunResult,
) -> None:
    payment_columns, invoice_columns = st.columns(2)
    normalized = []
    for panel, record_type, ids, frame, columns in (
        (payment_columns, "Payment", payment_ids, payments, PAYMENT_COLUMNS),
        (invoice_columns, "Invoice", invoice_ids, invoices, INVOICE_COLUMNS),
    ):
        with panel:
            st.subheader(f"Original {record_type.lower()}s")
            id_column = next(iter(columns))
            records = frame.loc[frame[id_column].isin(ids)]
            if records.empty:
                st.caption("No source records appear in this case.")
            else:
                st.dataframe(records[list(columns)].rename(columns=columns), hide_index=True, width="stretch")
                normalized.append(
                    records[[id_column, *NORMALIZED_COLUMNS]]
                    .rename(columns={id_column: "Record ID", **NORMALIZED_COLUMNS})
                    .assign(**{"Record type": record_type})
                )

    if normalized:
        with st.expander("Normalized source values"):
            values = pd.concat(normalized, ignore_index=True)
            st.dataframe(
                values[["Record type", "Record ID", *NORMALIZED_COLUMNS.values()]],
                column_config={"Normalized date": st.column_config.DateColumn(format="YYYY-MM-DD")},
                hide_index=True,
                width="stretch",
            )

    st.subheader("Matching evidence")
    comparisons = run.candidates
    comparisons = comparisons.loc[
        comparisons["payment_id"].isin(payment_ids) & comparisons["invoice_id"].isin(invoice_ids)
    ]
    if comparisons.empty:
        st.caption("The search produced no candidate comparisons for this case.")
        return
    available = [column for column in EVIDENCE_COLUMNS if column in comparisons.columns]
    st.dataframe(
        comparisons[available].rename(columns=EVIDENCE_COLUMNS),
        hide_index=True,
        width="stretch",
    )


def _review_note(
    case: ReviewCase,
    payments: pd.DataFrame,
    invoices: pd.DataFrame,
    run: RunResult,
    local_dir: Path,
    widget_key: str,
) -> None:
    st.subheader("Reviewer note")
    evidence = build_evidence(case, payments, invoices, run.candidates)
    cache_path = local_dir / "review_notes.sqlite3"
    result = get_review_note(evidence, cache_path)
    if result.source == "template" and llm_is_configured():
        st.caption("Drafting sends selected synthetic case records and comparisons to Groq.")
        if st.button("Draft note with Groq", key=f"{widget_key}-draft"):
            with st.spinner("Drafting a reviewer note…"):
                result = get_review_note(evidence, cache_path, use_llm=True)
            if result.source == "template":
                st.info("The hosted draft was unavailable. The template note is shown below.")

    st.caption("Groq-generated draft" if result.source == "llm" else "Template-generated note")
    st.text(result.note.observation)
    if result.note.evidence_ids:
        st.text("Evidence IDs · " + ", ".join(result.note.evidence_ids))
    st.caption("Next check")
    st.text(result.note.next_check)


def _save_review(
    case: ReviewCase,
    decisions: dict[str, list[ReviewDecision]],
    store: DecisionStore,
    dataset_key: str,
    run: RunResult,
    widget_key: str,
) -> None:
    history = decisions.get(case.case_id, [])
    status = review_status(case.payment_ids, history)
    st.subheader("Review decision")
    st.caption(status)
    if history:
        with st.expander("Saved decisions"):
            rows = [
                {
                    "Action": ACTION_LABELS[decision.action],
                    "Payment ID": decision.payment_id,
                    "Invoice ID": decision.invoice_id,
                    "Recorded (UTC)": decision.recorded_at,
                }
                for decision in history
            ]
            st.dataframe(rows, hide_index=True, width="stretch")
    if status in RESOLVED_STATUSES:
        return

    confirmations = [
        event
        for case_history in decisions.values()
        for event in case_history
        if event.action == "confirm_match"
    ]
    used_payments = set(run.accepted) | {event.payment_id for event in confirmations}
    used_invoices = set(run.accepted.values()) | {event.invoice_id for event in confirmations}
    available_invoices = set(case.invoice_ids) - used_invoices
    eligible: dict[str, set[str]] = {}
    for rows in (run.candidates, run.reference_claims):
        pairs = rows.loc[
            rows["payment_id"].isin(set(case.payment_ids) - used_payments)
            & rows["invoice_id"].isin(available_invoices),
            ["payment_id", "invoice_id"],
        ]
        for payment, invoice in pairs.itertuples(index=False, name=None):
            eligible.setdefault(payment, set()).add(invoice)

    actions = ["request_evidence", "dismiss_flag"]
    if eligible:
        actions.insert(0, "confirm_match")
    action = st.selectbox(
        "Action", actions, index=None, format_func=ACTION_LABELS.__getitem__, key=f"{widget_key}-action"
    )

    payment_id = None
    invoice_id = None
    if action == "confirm_match":
        payment_field, invoice_field = st.columns(2)
        payment_id = payment_field.selectbox(
            "Payment to confirm", sorted(eligible), index=None, key=f"{widget_key}-payment"
        )
        invoice_id = invoice_field.selectbox(
            "Invoice to confirm",
            sorted(eligible.get(payment_id, set())),
            index=None,
            disabled=payment_id is None,
            key=f"{widget_key}-invoice",
        )
    can_save = action is not None and (action != "confirm_match" or bool(payment_id and invoice_id))
    if st.button("Save decision", disabled=not can_save, key=f"{widget_key}-save"):
        try:
            store.record(dataset_key, case.case_id, action, payment_id=payment_id, invoice_id=invoice_id)
        except ValueError as error:
            st.error(str(error))
        except (OSError, sqlite3.Error):
            st.error("The decision store was unavailable. Please retry.")
        else:
            st.rerun()


def _review_case(
    case: ReviewCase,
    payments: pd.DataFrame,
    invoices: pd.DataFrame,
    run: RunResult,
    decisions: dict[str, list[ReviewDecision]],
    store: DecisionStore,
    dataset_key: str,
    local_dir: Path,
) -> None:
    st.text(f"{case.case_id} · {REASON_LABELS[case.reason]}")
    st.text(case.search_description)
    _show_records_and_comparisons(case.payment_ids, case.invoice_ids, payments, invoices, run)
    widget_key = f"{dataset_key}-{case.case_id}"
    _review_note(case, payments, invoices, run, local_dir, widget_key)
    _save_review(case, decisions, store, dataset_key, run, widget_key)


def main(local_dir: Path | None = None) -> None:
    st.set_page_config(page_title="Invoice reconciliation", layout="wide")
    local_dir = local_dir or PROJECT_DIR / ".local"
    generated = local_dir / "generated"
    artifacts = local_dir / "results"

    sources = {"Five demo cases": (DEMO_DIR, None)}
    if all((generated / name).is_file() for name in ("invoices.csv", "payments.csv")):
        sources["Generated data · exact baseline"] = (generated, None)
        if (artifacts / "model_run.json").is_file():
            sources["Generated data · trained model"] = (generated, artifacts)
    source = st.sidebar.radio("Dataset", list(sources))
    data_dir, artifact_dir = sources[source]

    st.title("Invoice reconciliation")
    st.caption("Synthetic portfolio demonstration · GBP full invoice payments")

    try:
        invoices, payments, run, digest = load_source(data_dir, artifact_dir, _source_version(data_dir, artifact_dir))
        dataset_key = f"{source}:{digest}"
        store = DecisionStore(local_dir / "review_decisions.sqlite3")
        decisions = store.decisions(dataset_key)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        st.error("Could not load this dataset or its decisions. Check the source files and local data directory.")
        return

    statuses = {case.case_id: review_status(case.payment_ids, decisions.get(case.case_id, [])) for case in run.cases}
    views = ["Dashboard", "Review queue"]
    if data_dir == DEMO_DIR:
        views.append("Demo walkthrough")
    view = st.radio("View", views, horizontal=True)
    if view == "Dashboard":
        drafted = cached_review_case_ids(
            run.cases, payments, invoices, run.candidates, local_dir / "review_notes.sqlite3"
        )
        show_dashboard(invoices, payments, run, statuses, drafted)
        return

    total, automatic, awaiting = st.columns(3)
    total.metric("Total payments", len(payments))
    automatic.metric("Automatic matches", len(run.accepted))
    awaiting.metric("Cases awaiting review", sum(status not in RESOLVED_STATUSES for status in statuses.values()))
    if view == "Demo walkthrough":
        scenario = st.selectbox("Demo case", list(DEMO_CASES))
        payment_ids = DEMO_CASES[scenario]
        st.header(scenario)
        case = next((case for case in run.cases if set(payment_ids).intersection(case.payment_ids)), None)
        if case is not None:
            _review_case(case, payments, invoices, run, decisions, store, dataset_key, local_dir)
        else:
            pairs = {payment_id: run.accepted[payment_id] for payment_id in payment_ids if payment_id in run.accepted}
            if pairs:
                links = (f"{payment_id} → {invoice_id}" for payment_id, invoice_id in pairs.items())
                st.text("Automatic matches · " + ", ".join(links))
            _show_records_and_comparisons(payment_ids, tuple(pairs.values()), payments, invoices, run)
        return

    st.header("Review queue")
    scope = st.radio("Show", ("Open cases", "All cases"), horizontal=True)
    visible = [case for case in run.cases if scope == "All cases" or statuses[case.case_id] not in RESOLVED_STATUSES]
    if not visible:
        st.info("The selected view has no review cases.")
        return
    rows = [
        {
            "Case": case.case_id,
            "Reason": REASON_LABELS[case.reason],
            "Payments": ", ".join(case.payment_ids),
            "Status": statuses[case.case_id],
        }
        for case in visible
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    by_id = {case.case_id: case for case in visible}
    case_id = st.selectbox(
        "Open case",
        list(by_id),
        format_func=lambda case_id: f"{case_id} · {REASON_LABELS[by_id[case_id].reason]}",
    )
    _review_case(by_id[case_id], payments, invoices, run, decisions, store, dataset_key, local_dir)


if __name__ == "__main__":
    main()
