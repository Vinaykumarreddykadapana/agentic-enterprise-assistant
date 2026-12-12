"""
Create a user or change their password and role.

    python -m backend.create_user alice
    python -m backend.create_user rita --reviewer
    python -m backend.create_user alice --disable

Asks for the password. Uses the administrator connection because
the application cannot change accounts.
"""

import argparse
import getpass
import re
import sys

from sqlalchemy.engine import make_url

from config.settings import settings

from memory.security import hash_password
from memory.setup import admin_connection


def save_user(user_id, password, is_reviewer=False):

    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{1,49}", user_id):

        raise ValueError(
            "Use 2 to 50 lowercase letters, digits, '.', '_', '-'"
        )

    database = make_url(settings.MEMORY_DATABASE_URL).database

    with admin_connection(database) as connection:

        connection.execute(
            """
            INSERT INTO app_users
                (user_id, password_hash, is_reviewer)
            VALUES (%s, %s, %s)
            ON CONFLICT (user_id) DO UPDATE SET
                password_hash = EXCLUDED.password_hash,
                is_reviewer = EXCLUDED.is_reviewer,
                is_active = TRUE
            """,
            (user_id, hash_password(password), is_reviewer)
        )


def disable_user(user_id):

    database = make_url(settings.MEMORY_DATABASE_URL).database

    with admin_connection(database) as connection:

        return connection.execute(
            "UPDATE app_users SET is_active = FALSE "
            "WHERE user_id = %s",
            (user_id,)
        ).rowcount


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("user_id")
    parser.add_argument("--reviewer", action="store_true")
    parser.add_argument("--disable", action="store_true")

    arguments = parser.parse_args()

    if arguments.disable:

        if not disable_user(arguments.user_id):
            raise SystemExit("There is no such user")

        print("User disabled")

    else:

        password = (
            getpass.getpass("Password (12+ characters): ")
            if sys.stdin.isatty()
            else sys.stdin.readline().rstrip("\n")
        )

        try:

            save_user(
                arguments.user_id, password, arguments.reviewer
            )

        except ValueError as error:

            raise SystemExit(str(error)) from None

        print("User saved")
