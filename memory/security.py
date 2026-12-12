"""Trusted identity, passwords and errors that are safe to show."""

import base64
import hashlib
import hmac
import secrets

from dataclasses import dataclass


@dataclass(frozen=True)
class Identity:

    """
    The person making a request.

    Create this only from a verified token or, for the local
    command line, from trusted configuration. Never create it
    from request fields or model output.
    """

    user_id: str

    is_reviewer: bool = False


class AssistantError(Exception):

    """An expected failure with a message for the user."""


class NotFoundError(AssistantError):

    """Missing, or owned by someone else. Both look the same."""


class ForbiddenError(AssistantError):
    """The user lacks the required role."""


class ConflictError(AssistantError):
    """The request does not match the current state."""


SCRYPT = {"n": 2**14, "r": 8, "p": 1}


def hash_password(password):

    if len(password) < 12:
        raise ValueError("Use at least 12 characters")

    salt = secrets.token_bytes(16)

    digest = hashlib.scrypt(
        password.encode(), salt=salt, **SCRYPT
    )

    return "$".join(
        base64.b64encode(part).decode()
        for part in (salt, digest)
    )


def verify_password(password, stored):

    salt, digest = (
        base64.b64decode(part) for part in stored.split("$")
    )

    return hmac.compare_digest(
        hashlib.scrypt(password.encode(), salt=salt, **SCRYPT),
        digest
    )
