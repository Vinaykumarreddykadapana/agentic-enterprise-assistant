"""
Command-line assistant with memory and human approval.

    python -m workflows.run_agent                 new conversation
    python -m workflows.run_agent --list          your conversations
    python -m workflows.run_agent --thread ID     continue one

You can stop while a draft awaits approval. Continue the same
conversation later to approve or reject it.
"""

import argparse

from config.settings import settings

from memory.conversation import create_thread, list_threads
from memory.security import AssistantError, Identity

from workflows.runner import (
    create_run,
    decide,
    execute_run,
    get_run,
    list_runs,
    recover_run
)


# For local development only: whoever can run this command is
# trusted. The API identifies people with signed tokens instead.

LOCAL_USER = Identity(settings.LOCAL_USER_ID, is_reviewer=True)


def show_list(title, items):

    print(f"\n{title}:")

    for item in items:
        print(f"- {item}")


def show_result(run):

    result = run["result"] or {}

    print("\nSTATUS:", run["status"])

    print("\nANSWER:")
    print(result.get("answer"))

    if result.get("report"):

        report = result["report"]

        show_list("KEY FINDINGS", report["key_findings"])
        show_list("RECOMMENDATIONS", report["recommendations"])
        show_list("LIMITATIONS", report["limitations"])

    if result.get("tool_calls"):

        show_list("MCP TOOL CALLS", [
            f"{call['tool']}: {call.get('code', call['status'])} "
            f"({call['duration_ms']} ms)"
            for call in result["tool_calls"]
        ])


def review(run):

    print("\nHUMAN REVIEW")
    print("Request:", run["request_id"])
    print("Digest: ", run["digest"])

    answer = ""

    while answer not in {"a", "r", "l"}:

        answer = input(
            "\n[a]pprove, [r]eject or decide [l]ater: "
        ).strip().lower()

    if answer == "l":

        print(
            "\nSaved. Continue with: python -m "
            f"workflows.run_agent --thread {run['thread_id']}"
        )

        return False

    decide(
        LOCAL_USER,
        run["request_id"],
        run["digest"],
        "approved" if answer == "a" else "rejected",
        input("Reason (optional): ")
    )

    run = get_run(LOCAL_USER, run["run_id"])

    print("\nSTATUS:", run["status"])

    if run["status"] == "completed":

        print(
            f"Report exported: reports/report_{run['request_id']}"
            ".pdf and .md"
        )

    return True


def main():

    parser = argparse.ArgumentParser(
        description="Agentic enterprise assistant"
    )

    parser.add_argument("--thread", help="Conversation ID")
    parser.add_argument("--list", action="store_true")

    arguments = parser.parse_args()

    if arguments.list:

        for thread in list_threads(LOCAL_USER.user_id):
            print(thread["thread_id"], thread["title"])

        return

    print("=" * 60)
    print("AGENTIC AI ENTERPRISE ASSISTANT")
    print("=" * 60)

    thread_id = arguments.thread or create_thread(
        LOCAL_USER.user_id
    )

    print("\nConversation:", thread_id)

    # Finish anything left over from an earlier session.

    for item in list_runs(LOCAL_USER, thread_id):

        if item["status"] in {"queued", "running"}:
            recover_run(LOCAL_USER, item["run_id"])

        run = get_run(LOCAL_USER, item["run_id"])

        if run["status"] == "awaiting_approval":

            print("\nUnfinished question:", run["question"])

            show_result(run)

            if not review(run):
                return

    while True:

        question = input(
            "\nEnter your business question (Enter to quit): "
        ).strip()

        if not question:
            return

        run_id, _ = create_run(LOCAL_USER, thread_id, question)

        execute_run(LOCAL_USER, run_id)

        run = get_run(LOCAL_USER, run_id)

        show_result(run)

        if run["status"] == "awaiting_approval" and not review(run):
            return


if __name__ == "__main__":

    try:

        main()

    except (EOFError, KeyboardInterrupt):

        print("\nStopped. Your conversation is saved.")

    except (AssistantError, ValueError) as error:

        raise SystemExit(f"\n{error}") from None
