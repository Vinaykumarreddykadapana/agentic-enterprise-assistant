"""
Run questions in the background.

The database is the queue, so nothing is lost when the API stops.
On startup, unfinished runs continue from their last checkpoint.
"""

import logging

from concurrent.futures import ThreadPoolExecutor

from config.settings import settings

from memory.connection import fetch_all
from memory.security import ConflictError, Identity

from workflows.runner import execute_run, recover_run


logger = logging.getLogger(__name__)


class Jobs:

    def __init__(self):

        # The local model answers one request at a time, so more
        # workers would only compete for it.

        self.pool = ThreadPoolExecutor(
            max_workers=settings.API_WORKERS,
            thread_name_prefix="workflow"
        )

    def submit(self, work, user_id, run_id):

        self.pool.submit(self._run, work, user_id, run_id)

    def _run(self, work, user_id, run_id):

        try:

            work(Identity(user_id), run_id)

        except ConflictError:

            # Another process is already working on it.

            logger.info("Run %s is already handled", run_id)

        except Exception:

            # The runner saved the failure for the user.

            logger.exception("Run %s failed", run_id)

    def start_run(self, user_id, run_id):

        self.submit(execute_run, user_id, run_id)

    def recover(self):

        for run in fetch_all(
            """
            SELECT run_id::text, user_id FROM workflow_runs
            WHERE status IN ('queued', 'running')
            ORDER BY created_at
            """
        ):
            self.submit(recover_run, run["user_id"], run["run_id"])

    def stop(self):

        self.pool.shutdown(wait=False, cancel_futures=True)
