"""Charts for the selected reconciliation run and its review activity."""

import altair as alt
import pandas as pd
import streamlit as st

from .matching import REASON_LABELS, RunResult
from .reviewer import RESOLVED_STATUSES


_AMBER = "#BD6B28"
_TEAL = "#197D78"
_BLUE = "#416BC1"
_SLATE = "#77879A"
_LEGEND = alt.Legend(orient="top", direction="horizontal", title=None)


def _monthly_activity(invoices: pd.DataFrame, payments: pd.DataFrame) -> None:
    st.subheader("Monthly activity")
    columns = ["date_norm", "amount_minor_norm", "currency_norm"]
    records = pd.concat(
        [invoices[columns].assign(series="Invoices"), payments[columns].assign(series="Payments")],
        ignore_index=True,
    )
    if records.empty:
        st.caption("No source records are available.")
        return

    monthly = (
        records.assign(month=records["date_norm"].dt.strftime("%Y-%m"))
        .groupby(["month", "series"], as_index=False)
        .agg(records=("date_norm", "size"), amount_minor=("amount_minor_norm", "sum"))
    )
    metric = alt.Y("records:Q", title="Records", axis=alt.Axis(tickMinStep=1, format="d"))
    tooltips = [
        alt.Tooltip("month:O", title="Month"),
        alt.Tooltip("series:N", title="Record type"),
        alt.Tooltip("records:Q", title="Records", format=",d"),
    ]
    if records["currency_norm"].eq("GBP").all():
        monthly["amount"] = monthly["amount_minor"] / 100
        tooltips.append(alt.Tooltip("amount:Q", title="Value (GBP)", format=",.2f"))
        if st.radio("Measure", ("Records", "Value (GBP)"), horizontal=True) == "Value (GBP)":
            metric = alt.Y("amount:Q", title="Value (GBP)", axis=alt.Axis(format="~s"))

    series = ["Invoices", "Payments"]
    chart = alt.Chart(monthly).mark_bar().encode(
        x=alt.X("month:O", title="Month", sort="ascending", axis=alt.Axis(labelAngle=-35)),
        xOffset=alt.XOffset("series:N", sort=series),
        y=metric,
        color=alt.Color("series:N", scale=alt.Scale(domain=series, range=[_SLATE, _BLUE]), legend=_LEGEND),
        tooltip=tooltips,
    ).properties(height=240)
    st.altair_chart(chart, width="stretch")


def _payment_outcomes(matched: int, flagged: int) -> None:
    st.subheader("Payment outcomes at matching time")
    if not matched and not flagged:
        st.caption("No payments were processed.")
        return

    outcomes = ["Automatically matched", "Flagged for review"]
    counts = pd.DataFrame({"outcome": outcomes, "payments": [matched, flagged]})
    chart = alt.Chart(counts).mark_bar().encode(
        x=alt.X("payments:Q", title="Payments", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("outcome:N", title=None, sort=outcomes),
        color=alt.Color("outcome:N", scale=alt.Scale(domain=outcomes, range=[_TEAL, _AMBER]), legend=None),
        tooltip=[alt.Tooltip("outcome:N", title="Outcome"), alt.Tooltip("payments:Q", title="Payments", format=",d")],
    ).properties(height=135)
    st.altair_chart(chart, width="stretch")


def _review_breakdown(cases: pd.DataFrame) -> None:
    st.subheader("Issues by reason")
    by_reason = cases.groupby(["reason", "status"], as_index=False).size().rename(columns={"size": "issues"})
    states = ["Open", "Resolved"]
    chart = alt.Chart(by_reason).mark_bar().encode(
        x=alt.X("issues:Q", title="Issues", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("reason:N", title=None, sort=cases["reason"].value_counts().index.tolist()),
        color=alt.Color("status:N", scale=alt.Scale(domain=states, range=[_AMBER, _TEAL]), legend=_LEGEND),
        tooltip=[alt.Tooltip("reason:N", title="Reason"), alt.Tooltip("status:N", title="Status"),
                 alt.Tooltip("issues:Q", title="Issues", format=",d")],
    ).properties(height=max(105, 35 * by_reason["reason"].nunique()))
    st.altair_chart(chart, width="stretch")


def _groq_breakdown(cases: pd.DataFrame) -> None:
    st.subheader("Groq draft coverage")
    with_draft = cases["draft"].eq("Validated draft")
    open_cases = cases["status"].eq("Open")
    draft_total, open_without, resolved_with = st.columns(3)
    draft_total.metric("Issues with Groq drafts", int(with_draft.sum()))
    open_without.metric("Open issues without a draft", int((open_cases & ~with_draft).sum()))
    resolved_with.metric("Resolved issues with a draft", int((~open_cases & with_draft).sum()))

    if not cases.empty:
        by_draft = cases.groupby(["status", "draft"], as_index=False).size().rename(columns={"size": "issues"})
        drafts = ["Validated draft", "No validated draft"]
        chart = alt.Chart(by_draft).mark_bar().encode(
            x=alt.X("issues:Q", title="Issues", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("status:N", title=None, sort=["Open", "Resolved"]),
            color=alt.Color("draft:N", scale=alt.Scale(domain=drafts, range=[_BLUE, _SLATE]), legend=_LEGEND),
            tooltip=[alt.Tooltip("status:N", title="Status"), alt.Tooltip("draft:N", title="Groq"),
                     alt.Tooltip("issues:Q", title="Issues", format=",d")],
        ).properties(height=100)
        st.altair_chart(chart, width="stretch")
    st.caption("Coverage counts validated drafts cached for the selected dataset and model. Reviewers close issues.")


def show_dashboard(
    invoices: pd.DataFrame,
    payments: pd.DataFrame,
    run: RunResult,
    statuses: dict[str, str],
    groq_case_ids: set[str],
) -> None:
    """Show source activity, matching results and human review progress."""
    st.header("Reconciliation overview")
    matched = len(run.accepted)
    flagged = len({payment_id for case in run.cases for payment_id in case.payment_ids})
    invoice_total, payment_total, match_total, flagged_total = st.columns(4)
    invoice_total.metric("Invoices", len(invoices))
    payment_total.metric("Payments", len(payments))
    match_total.metric("Automatically matched", matched)
    flagged_total.metric("Payments flagged", flagged)

    activity, outcomes = st.columns([2, 1])
    with activity:
        _monthly_activity(invoices, payments)
    with outcomes:
        _payment_outcomes(matched, flagged)

    cases = pd.DataFrame(
        [
            (REASON_LABELS[case.reason],
             "Resolved" if statuses[case.case_id] in RESOLVED_STATUSES else "Open",
             "Validated draft" if case.case_id in groq_case_ids else "No validated draft")
            for case in run.cases
        ],
        columns=["reason", "status", "draft"],
    )
    st.subheader("Review workload")
    open_count = int(cases["status"].eq("Open").sum())
    count, open_metric, resolved_metric = st.columns(3)
    count.metric("Issues flagged", len(cases))
    open_metric.metric("Open issues", open_count)
    resolved_metric.metric("Resolved issues", len(cases) - open_count)
    if cases.empty:
        st.info("There are no flagged issues in this dataset.")
    else:
        _review_breakdown(cases)
    _groq_breakdown(cases)
