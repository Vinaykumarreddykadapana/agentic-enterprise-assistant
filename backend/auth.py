"""Sign-in with passwords and short-lived signed tokens."""

import threading
import time

from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Annotated

import jwt

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from config.settings import settings

from memory.connection import fetch_one
from memory.security import Identity, hash_password, verify_password


ALGORITHM = "HS256"

ISSUER = "enterprise-assistant"

bearer = HTTPBearer(auto_error=False)

# Checked when a user does not exist, so that the response takes
# as long as it does for a wrong password.

UNKNOWN_USER_HASH = hash_password("no-user-has-this-password")


def signing_key():

    if len(settings.JWT_SECRET) < 32:

        raise RuntimeError(
            "JWT_SECRET needs at least 32 characters"
        )

    return settings.JWT_SECRET


def authenticate(user_id, password):

    """Return a token, or None if the sign-in is wrong."""

    user = fetch_one(
        """
        SELECT user_id, password_hash FROM app_users
        WHERE user_id = %s AND is_active
        """,
        (user_id,)
    )

    matches = verify_password(
        password,
        user["password_hash"] if user else UNKNOWN_USER_HASH
    )

    if not user or not matches:
        return None

    now = datetime.now(timezone.utc)

    return jwt.encode(
        {
            "sub": user["user_id"],
            "iss": ISSUER,
            "iat": now,
            "exp": now + timedelta(
                minutes=settings.JWT_MINUTES
            )
        },
        signing_key(),
        algorithm=ALGORITHM
    )


def current_user(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, Depends(bearer)
    ]
) -> Identity:

    """Build the identity from the token and the user table."""

    denied = HTTPException(
        401, "Sign in again",
        headers={"WWW-Authenticate": "Bearer"}
    )

    if credentials is None:
        raise denied

    try:

        claims = jwt.decode(
            credentials.credentials,
            signing_key(),
            algorithms=[ALGORITHM],
            issuer=ISSUER,
            options={"require": ["sub", "exp", "iss"]}
        )

    except jwt.InvalidTokenError as error:

        raise denied from error

    # Roles come from the database, not the token, so removing a
    # role or an account takes effect immediately.

    user = fetch_one(
        """
        SELECT user_id, is_reviewer FROM app_users
        WHERE user_id = %s AND is_active
        """,
        (claims["sub"],)
    )

    if not user:
        raise denied

    return Identity(user["user_id"], user["is_reviewer"])


User = Annotated[Identity, Depends(current_user)]


class RateLimit:

    """Allow a number of requests per minute for each caller."""

    def __init__(self, limit):

        self.limit = limit
        self.lock = threading.Lock()
        self.calls = defaultdict(deque)

    def check(self, caller):

        now = time.monotonic()

        with self.lock:

            # Forget idle callers so that memory stays bounded.

            if len(self.calls) > 10000:
                self.calls.clear()

            calls = self.calls[caller]

            while calls and calls[0] <= now - 60:
                calls.popleft()

            if len(calls) >= self.limit:

                raise HTTPException(
                    429, "Too many requests. Try again shortly",
                    headers={"Retry-After": "60"}
                )

            calls.append(now)


sign_in_limit = RateLimit(10)

question_limit = RateLimit(20)


def limit_sign_in(request: Request):

    sign_in_limit.check(
        request.client.host if request.client else "unknown"
    )


def limit_questions(user: User):

    question_limit.check(user.user_id)
