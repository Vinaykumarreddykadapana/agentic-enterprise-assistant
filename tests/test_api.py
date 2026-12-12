"""API security and behaviour with the real memory database."""

import time

from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt
import pytest

from fastapi.testclient import TestClient
from sqlalchemy.engine import make_url
from streamlit.testing.v1 import AppTest

from backend import auth, jobs
from backend.app import app
from backend.create_user import disable_user, save_user

from backend.jobs import Jobs

from config.settings import settings

from memory.setup import admin_connection

from tests.test_persistence import workflow  # noqa: F401

from workflows import runner


PASSWORD = "correct-horse-battery"


@pytest.fixture(scope="module")
def names():

    tag = uuid4().hex[:8]

    result = {
        name: f"test-{name}-{tag}"
        for name in ("alice", "bob", "rita")
    }

    for name, user_id in result.items():
        save_user(user_id, PASSWORD, is_reviewer=name == "rita")

    yield result

    database = make_url(settings.MEMORY_DATABASE_URL).database

    ids = list(result.values())

    with admin_connection(database) as connection:

        for (thread_id,) in connection.execute(
            "SELECT thread_id::text FROM conversation_threads "
            "WHERE user_id = ANY(%s)", (ids,)
        ).fetchall():

            runner.get_graph().checkpointer.delete_thread(thread_id)

        for table in (
            "conversation_threads", "user_memories", "app_users"
        ):

            connection.execute(
                f"DELETE FROM {table} WHERE user_id = ANY(%s)",
                (ids,)
            )


@pytest.fixture
def api(monkeypatch):

    for limit in (auth.sign_in_limit, auth.question_limit):
        limit.calls.clear()

    # This database may hold real unfinished questions. Tests must
    # not continue them with replaced agents.

    monkeypatch.setattr(Jobs, "recover", lambda self: None)

    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def headers(api, user_id):

    response = api.post("/auth/token", json={
        "user_id": user_id, "password": PASSWORD
    })

    assert response.status_code == 200

    return {
        "Authorization": f"Bearer {response.json()['access_token']}"
    }


def ask(api, user, question="What is the policy?"):

    thread_id = api.post("/threads", headers=user).json()["thread_id"]

    response = api.post(
        f"/threads/{thread_id}/messages",
        json={"question": question}, headers=user
    )

    assert response.status_code == 202

    return thread_id, wait(api, user, response.json()["run_id"])


def wait(api, user, run_id):

    for _ in range(100):

        run = api.get(f"/runs/{run_id}", headers=user).json()

        if run["status"] not in {"queued", "running"}:
            return run

        time.sleep(0.1)

    raise AssertionError("The run did not finish")


@pytest.fixture
def reports(workflow, monkeypatch):  # noqa: F811

    """Let the API serve files from the test directory."""

    monkeypatch.chdir(workflow.parent)

    folder = workflow.parent / "reports"
    folder.mkdir(exist_ok=True)

    monkeypatch.setattr(
        "tools.report_generator.REPORT_DIRECTORY", folder
    )

    return folder


def test_approved_report_can_be_downloaded(api, names, reports):

    alice = headers(api, names["alice"])
    rita = headers(api, names["rita"])
    bob = headers(api, names["bob"])

    thread_id, run = ask(api, alice)

    assert run["status"] == "awaiting_approval"

    url = f"/reports/{run['request_id']}"

    assert api.get(f"{url}/pdf", headers=alice).status_code == 404

    [draft] = [
        item for item in api.get("/approvals", headers=rita).json()
        if item["request_id"] == run["request_id"]
    ]

    decision = {"digest": draft["digest"], "decision": "approved"}

    endpoint = f"/approvals/{run['request_id']}"

    # Only a reviewer, and only for the draft they reviewed.

    for person, body, status in [
        (alice, decision, 403),
        (bob, decision, 403),
        (rita, {**decision, "digest": "0" * 64}, 409),
        (rita, {**decision, "digest": "short"}, 422),
        (rita, {**decision, "decision": "maybe"}, 422),
        (rita, decision, 200),
        (rita, decision, 409)
    ]:

        assert api.post(
            endpoint, json=body, headers=person
        ).status_code == status, (body, status)

    pdf = api.get(f"{url}/pdf", headers=alice)

    assert pdf.content[:4] == b"%PDF"
    assert api.get(f"{url}/md", headers=rita).status_code == 200

    # Another user cannot see any part of it.

    for path in (
        f"{url}/pdf",
        f"/runs/{run['run_id']}",
        f"/runs/{run['run_id']}/charts/0",
        f"/threads/{thread_id}/runs",
        f"/threads/{thread_id}/messages"
    ):
        assert api.get(path, headers=bob).status_code == 404, path

    assert api.post(
        f"/threads/{thread_id}/messages",
        json={"question": "Hello"}, headers=bob
    ).status_code == 404

    assert api.get(
        f"{url}/..%2f..%2f.env", headers=alice
    ).status_code in {404, 422}


def test_rejected_report_has_no_file(api, names, reports):

    alice = headers(api, names["alice"])
    rita = headers(api, names["rita"])

    _, run = ask(api, alice)

    assert api.post(
        f"/approvals/{run['request_id']}",
        json={
            "digest": run["digest"],
            "decision": "rejected",
            "reason": "Too vague"
        },
        headers=rita
    ).json() == {"status": "rejected"}

    assert api.get(
        f"/reports/{run['request_id']}/pdf", headers=alice
    ).status_code == 404

    assert api.get(
        f"/runs/{run['run_id']}", headers=alice
    ).json()["reason"] == "Too vague"


def test_a_repeated_request_creates_one_run(api, names, reports):

    alice = headers(api, names["alice"])

    thread_id = api.post(
        "/threads", headers=alice
    ).json()["thread_id"]

    def send(question, key):

        return api.post(
            f"/threads/{thread_id}/messages",
            json={"question": question},
            headers={**alice, "Idempotency-Key": key}
        )

    key = uuid4().hex

    first = send("What is the policy?", key).json()["run_id"]

    assert send("What is the policy?", key).json()["run_id"] == first

    wait(api, alice, first)

    # A second question must wait for the approval.

    assert send("Another one", uuid4().hex).status_code == 409


def token(**changes):

    claims = {
        "sub": "someone",
        "iss": auth.ISSUER,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
        **changes
    }

    return {
        key: value for key, value in claims.items()
        if value is not None
    }


def test_invalid_tokens(api, names):

    good = settings.JWT_SECRET
    alice = names["alice"]
    past = datetime.now(timezone.utc) - timedelta(minutes=1)

    attempts = [
        jwt.encode(token(sub=alice), "x" * 40, "HS256"),
        jwt.encode(token(sub=alice, exp=past), good, "HS256"),
        jwt.encode(token(sub=alice, exp=None), good, "HS256"),
        jwt.encode(token(sub=alice, iss="other"), good, "HS256"),
        jwt.encode(token(sub=alice), None, "none"),
        jwt.encode(token(sub="no-such-user"), good, "HS256"),
        "not-a-token"
    ]

    for attempt in attempts:

        assert api.get("/threads", headers={
            "Authorization": f"Bearer {attempt}"
        }).status_code == 401

    for method, path in [
        ("GET", "/threads"), ("POST", "/threads"),
        ("GET", "/approvals"), ("GET", "/memories"),
        ("GET", f"/runs/{uuid4()}"),
        ("POST", f"/approvals/{uuid4()}"),
        ("GET", f"/reports/{uuid4()}/pdf")
    ]:
        assert api.request(method, path).status_code == 401, path


def test_disabled_user_loses_access_at_once(api):

    user_id = f"test-temp-{uuid4().hex[:8]}"

    save_user(user_id, PASSWORD)

    try:

        user = headers(api, user_id)

        assert api.get("/me", headers=user).status_code == 200

        disable_user(user_id)

        assert api.get("/me", headers=user).status_code == 401

    finally:

        database = make_url(settings.MEMORY_DATABASE_URL).database

        with admin_connection(database) as connection:

            connection.execute(
                "DELETE FROM app_users WHERE user_id = %s",
                (user_id,)
            )


def test_sign_in_is_limited(api, names):

    codes = [
        api.post("/auth/token", json={
            "user_id": user_id, "password": "wrong-password"
        }).status_code
        for user_id in [names["alice"], "nobody"] * 6
    ]

    assert codes == [401] * 10 + [429] * 2


def test_input_limits(api, names):

    alice = headers(api, names["alice"])

    thread_id = api.post(
        "/threads", headers=alice
    ).json()["thread_id"]

    for question in ("", "   ", "x" * 2001):

        assert api.post(
            f"/threads/{thread_id}/messages",
            json={"question": question}, headers=alice
        ).status_code == 422


def test_memories_are_private(api, names):

    alice = headers(api, names["alice"])
    bob = headers(api, names["bob"])

    memory = api.post(
        "/memories", json={"content": "Keep it short"}, headers=alice
    ).json()

    path = f"/memories/{memory['memory_id']}"

    assert api.get("/memories", headers=bob).json() == []
    assert api.delete(path, headers=bob).status_code == 404
    assert api.delete(path, headers=alice).status_code == 204


def test_internal_errors_are_hidden(api, names, monkeypatch):

    def fail(*_):
        raise RuntimeError("password=hunter2")

    monkeypatch.setattr(runner, "get_run", fail)

    response = api.get(
        f"/runs/{uuid4()}", headers=headers(api, names["alice"])
    )

    assert response.status_code == 500
    assert "hunter2" not in response.text
    assert response.headers["X-Request-ID"]


def test_unfinished_runs_continue_after_a_restart(
    names, reports, monkeypatch
):

    from memory.conversation import create_thread
    from memory.security import Identity

    alice = Identity(names["alice"])

    thread_id = create_thread(alice.user_id)

    run_id, _ = runner.create_run(alice, thread_id, "Continue me")

    # Starting the API picks up the queued run. Hide the runs of
    # real users from this test.

    find_runs = jobs.fetch_all

    monkeypatch.setattr(jobs, "fetch_all", lambda query: [
        run for run in find_runs(query)
        if run["user_id"] == alice.user_id
    ])

    with TestClient(app) as client:

        auth.sign_in_limit.calls.clear()

        run = wait(client, headers(client, alice.user_id), run_id)

    assert run["status"] == "awaiting_approval"


def test_interface_walkthrough(api, names, reports, monkeypatch):

    """Ask, review and download through the real interface."""

    import httpx

    def through_test_client(method, url, **options):

        options.pop("timeout", None)

        return api.request(
            method, url.removeprefix(settings.API_URL), **options
        )

    monkeypatch.setattr(httpx, "request", through_test_client)

    script = str(
        runner.__file__
    ).replace("workflows/runner.py", "frontend/app.py")

    def sign_in(user_id, password=PASSWORD):

        page = AppTest.from_file(script, default_timeout=60).run()

        page.text_input[0].set_value(user_id)
        page.text_input[1].set_value(password)

        page.button[0].click().run()

        assert not page.exception

        return page

    denied = sign_in(names["alice"], "wrong-password")

    assert "Wrong user name" in denied.error[0].value

    alice = sign_in(names["alice"])

    assert "Review drafts" not in alice.radio[0].options

    question = f"Interface question {uuid4().hex[:6]}"

    alice.chat_input[0].set_value(question).run()

    assert not alice.exception
    assert alice.chat_input[0].disabled

    rita = sign_in(names["rita"])

    rita.radio[0].set_value("Review drafts").run()

    draft = next(
        item for item in api.get(
            "/approvals", headers=headers(api, names["rita"])
        ).json() if item["question"] == question
    )

    rita.button(key=f"approved-{draft['request_id']}").click().run()

    assert not rita.exception
    assert rita.success[0].value == "Approved and exported"

    alice.run()

    assert not alice.exception
    assert not alice.chat_input[0].disabled
    assert len(alice.get("download_button")) == 2
