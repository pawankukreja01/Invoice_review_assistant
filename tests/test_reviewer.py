import pytest

from reconciliation.reviewer import DecisionStore, review_status


def test_decisions_persist_and_keep_multi_payment_case_open(tmp_path):
    location = tmp_path / "review_decisions.sqlite3"
    store = DecisionStore(location)
    store.record("demo", "case-1", "request_evidence")
    store.record("demo", "case-1", "confirm_match", payment_id="PAY-31", invoice_id="INV-1042")

    reopened = DecisionStore(location)
    history = reopened.decisions("demo")["case-1"]
    assert [event.action for event in history] == ["request_evidence", "confirm_match"]
    assert history[-1].invoice_id == "INV-1042"
    assert review_status(("PAY-31", "PAY-44"), history) == "Partially confirmed"
    assert reopened.decisions("generated") == {}

    reopened.record("demo", "case-1", "confirm_match", payment_id="PAY-44", invoice_id="INV-1088")
    assert review_status(("PAY-31", "PAY-44"), reopened.decisions("demo")["case-1"]) == "Confirmed"


def test_confirmation_is_one_to_one_and_dismissal_is_persisted(tmp_path):
    store = DecisionStore(tmp_path / "review_decisions.sqlite3")
    store.record("demo", "case-1", "confirm_match", payment_id="PAY-31", invoice_id="INV-1042")
    with pytest.raises(ValueError, match="already been confirmed"):
        store.record("demo", "case-2", "confirm_match", payment_id="PAY-44", invoice_id="INV-1042")
    with pytest.raises(ValueError, match="requires a payment and an invoice"):
        store.record("demo", "case-2", "confirm_match", payment_id="PAY-44")

    store.record("demo", "case-2", "dismiss_flag")
    assert review_status(("PAY-44",), store.decisions("demo")["case-2"]) == "Dismissed"
    with pytest.raises(ValueError, match="already been dismissed"):
        store.record("demo", "case-2", "request_evidence")


def _launch_app(local_dir):
    from pathlib import Path

    from app import main

    main(Path(local_dir))


def test_demo_app_offline_and_request_evidence(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("GROQ_API_KEY", "")
    app = AppTest.from_function(_launch_app, args=(str(tmp_path),), default_timeout=45).run()
    assert not app.exception
    assert next(radio for radio in app.radio if radio.label == "View").value == "Dashboard"
    next(radio for radio in app.radio if radio.label == "View").set_value("Review queue").run()
    assert {metric.label: metric.value for metric in app.metric} == {
        "Total payments": "7", "Automatic matches": "3", "Cases awaiting review": "3",
    }
    assert "Template-generated note" in {caption.value for caption in app.caption}
    assert "Draft note with Groq" not in {button.label for button in app.button}

    next(radio for radio in app.radio if radio.label == "View").set_value("Demo walkthrough").run()
    assert "Normalized source values" in {expander.label for expander in app.expander}
    normalized = next(table.value for table in app.dataframe if "Normalized reference" in table.value)
    assert set(normalized["Record type"]) == {"Payment", "Invoice"}
    assert normalized.loc[normalized["Record ID"] == "PAY-10", "Normalized reference"].item() == "inv1010"

    next(select for select in app.selectbox if select.label == "Demo case").select("Legitimate recurring payments").run()
    assert any("PAY-51" in line.value and "PAY-52" in line.value for line in app.text)

    next(select for select in app.selectbox if select.label == "Demo case").select("Possible duplicate payment").run()
    next(select for select in app.selectbox if select.label == "Action").select("request_evidence").run()
    next(button for button in app.button if button.label == "Save decision").click().run()
    assert not app.exception
    assert "Evidence requested" in {caption.value for caption in app.caption}
    assert any("Request evidence" in table.value.to_string() for table in app.dataframe)

    next(select for select in app.selectbox if select.label == "Action").select("confirm_match").run()
    next(select for select in app.selectbox if select.label == "Payment to confirm").select("PAY-31").run()
    next(select for select in app.selectbox if select.label == "Invoice to confirm").select("INV-1042").run()
    next(button for button in app.button if button.label == "Save decision").click().run()
    assert not app.exception
    assert "Partially confirmed" in {caption.value for caption in app.caption}
    assert next(metric for metric in app.metric if metric.label == "Automatic matches").value == "3"

    next(select for select in app.selectbox if select.label == "Action").select("dismiss_flag").run()
    next(button for button in app.button if button.label == "Save decision").click().run()
    assert not app.exception
    assert "Dismissed" in {caption.value for caption in app.caption}
    assert next(metric for metric in app.metric if metric.label == "Cases awaiting review").value == "2"


def test_dashboard_counts_cached_groq_drafts_and_reviewer_resolutions_separately(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from reconciliation import notes

    monkeypatch.setenv("GROQ_API_KEY", "fixture-key")
    monkeypatch.setenv("GROQ_MODEL", "")
    requests = []

    def draft(_key, _model, _payload, evidence):
        requests.append(evidence.case_id)
        return notes.template_note(evidence)

    monkeypatch.setattr(notes, "_request_note", draft)
    app = AppTest.from_function(_launch_app, args=(str(tmp_path),), default_timeout=45).run()
    assert not app.exception

    def metrics():
        return {metric.label: metric.value for metric in app.metric}

    assert metrics()["Invoices"] == "6"
    assert metrics()["Payments"] == "7"
    assert metrics()["Payments flagged"] == "4"
    assert metrics()["Issues flagged"] == "3"
    assert metrics()["Open issues"] == "3"
    assert metrics()["Issues with Groq drafts"] == "0"
    assert len(app.get("vega_lite_chart")) == 4
    assert requests == []

    next(view for view in app.radio if view.label == "View").set_value("Review queue").run()
    next(button for button in app.button if button.label == "Draft note with Groq").click().run()
    assert len(requests) == 1

    next(view for view in app.radio if view.label == "View").set_value("Dashboard").run()
    assert not app.exception
    assert metrics()["Issues with Groq drafts"] == "1"
    assert metrics()["Open issues without a draft"] == "2"
    assert metrics()["Open issues"] == "3"
    assert metrics()["Resolved issues"] == "0"

    next(view for view in app.radio if view.label == "View").set_value("Review queue").run()
    next(action for action in app.selectbox if action.label == "Action").select("request_evidence").run()
    next(button for button in app.button if button.label == "Save decision").click().run()
    next(view for view in app.radio if view.label == "View").set_value("Dashboard").run()
    assert metrics()["Open issues"] == "3"

    next(view for view in app.radio if view.label == "View").set_value("Review queue").run()
    next(action for action in app.selectbox if action.label == "Action").select("dismiss_flag").run()
    next(button for button in app.button if button.label == "Save decision").click().run()
    next(view for view in app.radio if view.label == "View").set_value("Dashboard").run()
    assert not app.exception
    assert metrics()["Open issues"] == "2"
    assert metrics()["Resolved issues"] == "1"
    assert metrics()["Resolved issues with a draft"] == "1"
    assert len(requests) == 1
