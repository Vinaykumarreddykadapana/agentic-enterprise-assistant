"""What exactly a reviewer approves."""

import hashlib
import json
import shutil

from pathlib import Path


def file_hash(path):

    path = Path(path)

    if not path.is_file():
        return None

    return hashlib.sha256(path.read_bytes()).hexdigest()


def keep_chart(path):

    """
    Copy a chart to a name based on its content.

    The chart generator reuses file names, so another run could
    otherwise replace a chart while its draft awaits review.
    """

    digest = file_hash(path)

    if digest is None:
        return str(path)

    path = Path(path)

    kept = path.with_name(f"{path.stem}_{digest[:16]}.png")

    if not kept.exists():
        shutil.copyfile(path, kept)

    return str(kept)


def report_digest(state):

    """Hash everything that affects the exported report."""

    content = {
        "question": state["question"],
        "report": state["report"],
        "validation": state["validation"],
        "evidence": state["evidence"],
        "charts": [
            [str(path), file_hash(path)]
            for path in state.get("charts", [])
        ]
    }

    canonical = json.dumps(
        content,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str
    )

    return hashlib.sha256(canonical.encode()).hexdigest()
