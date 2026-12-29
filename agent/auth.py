"""
JWT authentication (AGENT_AUTH_MODE=jwt; ShipNod decision: PyJWT, HS256 shared secret).

The agent only verifies tokens; the store's sign-in system issues them. Rules:
    - algorithm HS256 only (rejects "none" and algorithm-confusion tricks)
    - exp and sub are required; iss and aud are checked when AGENT_JWT_ISSUER / AGENT_JWT_AUDIENCE are set
    - the customer is the "email" claim if present, else "sub"; it must look like an email address
    - the secret (AGENT_JWT_SECRET) must be at least 32 bytes

Dev tokens for the mock customers:
    python -m agent.auth mint alice@example.com --minutes 60
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime, timedelta, timezone

import jwt

ALGORITHM = "HS256"
MIN_SECRET_BYTES = 32
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class InvalidToken(ValueError):
    """The bearer token is missing claims, expired, badly signed or otherwise unusable."""


def check_secret(secret: str | None) -> str:
    if not secret or len(secret.encode("utf-8")) < MIN_SECRET_BYTES:
        raise ValueError(f"AGENT_JWT_SECRET must be at least {MIN_SECRET_BYTES} bytes")
    return secret


def verify_token(token: str, secret: str, issuer: str | None = None, audience: str | None = None,
                 leeway_s: int = 30) -> str:
    """Return the customer's email from a valid token, or raise InvalidToken."""
    issuer, audience = issuer or None, audience or None  # "" means not configured
    try:
        claims = jwt.decode(
            token, secret, algorithms=[ALGORITHM], issuer=issuer, audience=audience, leeway=leeway_s,
            options={"require": ["exp", "sub"], "verify_aud": audience is not None},
        )
    except jwt.PyJWTError as exc:
        raise InvalidToken(type(exc).__name__) from exc
    email = str(claims.get("email") or claims["sub"]).strip().lower()
    if not _EMAIL.match(email):
        raise InvalidToken("subject is not an email address")
    return email


def mint_token(email: str, secret: str, minutes: int = 60, issuer: str | None = None,
               audience: str | None = None) -> str:
    """Issue a token (development, tests and the Streamlit demo UI, which signs server-side)."""
    now = datetime.now(timezone.utc)
    claims = {"sub": email.strip().lower(), "iat": now, "exp": now + timedelta(minutes=minutes)}
    if issuer:
        claims["iss"] = issuer
    if audience:
        claims["aud"] = audience
    return jwt.encode(claims, check_secret(secret), algorithm=ALGORITHM)


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description="Mint a development JWT for the agent service.")
    sub = parser.add_subparsers(dest="command", required=True)
    mint = sub.add_parser("mint", help="print a token for a customer email")
    mint.add_argument("email")
    mint.add_argument("--minutes", type=int, default=60)
    args = parser.parse_args(argv)

    load_dotenv()
    try:
        print(mint_token(args.email, os.getenv("AGENT_JWT_SECRET", ""), args.minutes,
                         os.getenv("AGENT_JWT_ISSUER") or None, os.getenv("AGENT_JWT_AUDIENCE") or None))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
