"""
Streamlit interface. All data comes from the API.

Run with: streamlit run frontend/app.py
"""

import time

from uuid import uuid4

import httpx
import streamlit as st

from config.settings import settings


POLL_SECONDS = 2

MAX_POLLS = 450

STATUS_LABELS = {
    "queued": "Waiting to start",
    "running": "Working on it",
    "awaiting_approval": "Draft, waiting for a reviewer",
    "completed": "Approved and exported",
    "rejected": "Rejected by the reviewer",
    "unsupported": "Outside what the assistant can do",
    "failed": "Could not be completed"
}


st.set_page_config(
    page_title="Enterprise Assistant", layout="wide"
)


# --------------------------------------------------
# API
# --------------------------------------------------

class APIError(Exception):
    """A message from the API that can be shown."""


def call(method, path, raw=False, **options):

    headers = options.pop("headers", {})

    if st.session_state.get("token"):
        headers["Authorization"] = (
            f"Bearer {st.session_state.token}"
        )

    try:

        response = httpx.request(
            method, settings.API_URL + path,
            headers=headers, timeout=60, **options
        )

    except httpx.HTTPError as error:

        raise APIError(
            "The assistant service is not reachable"
        ) from error

    if response.status_code == 401 and "token" in st.session_state:

        sign_out()

    if response.is_error:

        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError):
            detail = "Something went wrong"

        raise APIError(
            detail if isinstance(detail, str)
            else "The request is not valid"
        )

    if raw:
        return response.content

    return response.json() if response.content else None


def sign_out():

    st.session_state.clear()

    st.rerun()


# --------------------------------------------------
# PAGES
# --------------------------------------------------

def sign_in_page():

    st.title("Enterprise Assistant")

    with st.form("sign_in"):

        user_id = st.text_input("User name")
        password = st.text_input("Password", type="password")

        if st.form_submit_button("Sign in"):

            token = call("POST", "/auth/token", json={
                "user_id": user_id or " ",
                "password": password or " "
            })["access_token"]

            st.session_state.token = token
            st.session_state.user = call("GET", "/me")

            st.rerun()


def show_report(report):

    st.subheader(report["title"])

    # Report text comes from a model, so do not render HTML.

    st.write(report["executive_summary"])

    for title, key in [
        ("Key findings", "key_findings"),
        ("Recommendations", "recommendations"),
        ("Limitations", "limitations")
    ]:

        if report[key]:

            st.markdown(f"**{title}**")

            for item in report[key]:
                st.markdown(f"- {item}")


def show_evidence(evidence):

    with st.expander(f"Evidence ({len(evidence)})"):

        for evidence_id, item in evidence.items():

            if "analysis_type" in item:

                title = f"{item['analysis_type']} analysis"

                if item.get("model_version"):
                    title += f", model {item['model_version']}"

            else:

                title = item.get("source", "SQL query")

            st.markdown(f"**[{evidence_id}]** {title}")

            if "content" in item:
                st.text(item["content"])
            elif item.get("records"):
                st.dataframe(item["records"])
                st.code(item["sql"], language="sql")
            else:
                st.json(item, expanded=False)


def show_run(run):

    result = run["result"] or {}

    st.caption(STATUS_LABELS.get(run["status"], run["status"]))

    if result.get("report"):

        show_report(result["report"])

        for index, _ in enumerate(result.get("charts", [])):

            st.image(
                call(
                    "GET",
                    f"/runs/{run['run_id']}/charts/{index}",
                    raw=True
                ),
                width=600
            )

        show_evidence(result.get("evidence", {}))

    elif result.get("answer"):

        st.write(result["answer"])

    if run["status"] == "rejected" and run["reason"]:
        st.info(f"Reviewer's reason: {run['reason']}")

    if run["status"] == "completed":

        columns = st.columns(2)

        for column, file_type in zip(
            columns, ("pdf", "md"), strict=True
        ):

            column.download_button(
                f"Download {file_type.upper()}",
                call(
                    "GET",
                    f"/reports/{run['request_id']}/{file_type}",
                    raw=True
                ),
                file_name=f"report.{file_type}",
                key=f"{run['run_id']}-{file_type}"
            )


def wait_for(run_id):

    with st.status("Working on your question") as status:

        shown = None

        for _ in range(MAX_POLLS):

            run = call("GET", f"/runs/{run_id}")

            if run["status"] not in {"queued", "running"}:

                status.update(label="Done", state="complete")

                return

            if run["status"] != shown:

                shown = run["status"]

                st.write(STATUS_LABELS[shown])

            time.sleep(POLL_SECONDS)

        st.warning(
            "This is taking longer than expected. "
            "Open the conversation again later."
        )


def conversation_page():

    thread_id = st.session_state.get("thread_id")

    if not thread_id:

        st.title("Ask a business question")

        st.write(
            "For example: Analyse customer churn and recommend "
            "actions based on company retention policy."
        )

    runs = (
        call("GET", f"/threads/{thread_id}/runs")
        if thread_id else []
    )

    for item in runs:

        with st.chat_message("user"):
            st.write(item["question"])

        with st.chat_message("assistant"):

            if item["status"] in {"queued", "running"}:
                wait_for(item["run_id"])

            show_run(call("GET", f"/runs/{item['run_id']}"))

    waiting = bool(runs) and (
        call("GET", f"/runs/{runs[-1]['run_id']}")["status"]
        == "awaiting_approval"
    )

    question = st.chat_input(
        "A reviewer must decide on the draft first"
        if waiting else "Your question",
        disabled=waiting,
        max_chars=2000
    )

    if question:

        if not thread_id:

            thread_id = call("POST", "/threads")["thread_id"]

            st.session_state.thread_id = thread_id

        # One key per submitted question: if this script runs
        # again, the API returns the same run.

        call(
            "POST", f"/threads/{thread_id}/messages",
            json={"question": question},
            headers={"Idempotency-Key": uuid4().hex}
        )

        st.rerun()


def approvals_page():

    st.title("Drafts waiting for review")

    drafts = call("GET", "/approvals")

    if not drafts:
        st.write("There is nothing to review.")

    for draft in drafts:

        with st.container(border=True):

            st.caption(
                f"Requested by {draft['requested_by']}: "
                f"{draft['question']}"
            )

            show_report(draft["report"])
            show_evidence(draft["evidence"])

            st.caption(f"Digest {draft['digest'][:16]}")

            reason = st.text_input(
                "Reason", key=f"reason-{draft['request_id']}",
                max_chars=500
            )

            approve, reject = st.columns(2)

            for column, label, decision in [
                (approve, "Approve", "approved"),
                (reject, "Reject", "rejected")
            ]:

                if column.button(
                    label, key=f"{decision}-{draft['request_id']}"
                ):

                    # Send the digest of the draft on this page.

                    result = call(
                        "POST", f"/approvals/{draft['request_id']}",
                        json={
                            "digest": draft["digest"],
                            "decision": decision,
                            "reason": reason
                        }
                    )

                    st.session_state.notice = STATUS_LABELS[
                        result["status"]
                    ]

                    st.rerun()


def memories_page():

    st.title("Saved preferences")

    st.write(
        "These change how reports are written. They do not change "
        "the data or your permissions."
    )

    for memory in call("GET", "/memories"):

        text, remove = st.columns([5, 1])

        text.write(memory["content"])

        if remove.button("Delete", key=memory["memory_id"]):

            call("DELETE", f"/memories/{memory['memory_id']}")

            st.rerun()

    with st.form("memory", clear_on_submit=True):

        content = st.text_input("New preference", max_chars=500)

        if st.form_submit_button("Save") and content.strip():

            call("POST", "/memories", json={"content": content})

            st.rerun()


def sidebar():

    with st.sidebar:

        user = st.session_state.user

        st.write(f"Signed in as **{user['user_id']}**")

        pages = ["Conversation", "Preferences"]

        if user["is_reviewer"]:
            pages.insert(1, "Review drafts")

        page = st.radio("Page", pages)

        if st.button("New conversation"):

            st.session_state.thread_id = None

            st.rerun()

        for thread in call("GET", "/threads"):

            if st.button(
                thread["title"][:40], key=thread["thread_id"]
            ):

                st.session_state.thread_id = thread["thread_id"]

                st.rerun()

        if st.button("Sign out"):
            sign_out()

    return page


def main():

    try:

        if not st.session_state.get("token"):

            sign_in_page()

            return

        page = sidebar()

        if st.session_state.get("notice"):
            st.success(st.session_state.pop("notice"))

        {
            "Conversation": conversation_page,
            "Review drafts": approvals_page,
            "Preferences": memories_page
        }[page]()

    except APIError as error:

        st.error(str(error))


main()
