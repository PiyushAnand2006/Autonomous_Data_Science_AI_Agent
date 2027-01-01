"""Operator-provisioned accounts. Run python -m aads.api.accounts to hash a password."""
import getpass
import hashlib
import json
import os
import secrets
import time

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from aads.api.jobs import database


class Login(BaseModel):
    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=1024, repr=False)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def configured():
    accounts = json.loads(os.getenv("AADS_ACCOUNTS", "{}"))
    if not isinstance(accounts, dict) or any(not user or not encoded.startswith("$argon2id$") for user, encoded in accounts.items()):
        raise RuntimeError("Set AADS_ACCOUNTS to username / Argon2id hash pairs")
    if os.getenv("AADS_ENV", "development") != "development" and not accounts:
        raise RuntimeError("Accounts required outside development")
    return accounts


def identity(user, encoded):
    # Password rotation invalidates existing sessions without changing the workspace.
    return digest("account:" + user) + ":" + digest(encoded)


def last_run(db, owner):
    last = db.execute("SELECT id FROM jobs WHERE owner=? AND status!='error' ORDER BY updated DESC LIMIT 1",
                      (owner,)).fetchone()
    return last["id"] if last else None


def authenticate(root, token, accounts, include_last):
    with database(root) as db:
        row = db.execute("SELECT owner FROM sessions WHERE digest=? AND expires>?", (digest(token), time.time())).fetchone()
        if row:
            for user, encoded in accounts.items():
                if row["owner"] == identity(user, encoded):
                    owner = row["owner"].split(":")[0]
                    return user, owner, last_run(db, owner) if include_last else None
    return None, None, None


def login(root, accounts, body, previous):
    if not accounts:
        raise HTTPException(404)
    encoded = accounts.get(body.username)
    try:
        PasswordHasher().verify(encoded or next(iter(accounts.values())), body.password)
    except VerificationError:
        raise HTTPException(401, "Invalid login") from None
    if not encoded:
        raise HTTPException(401, "Invalid login")
    token = secrets.token_hex(32)
    with database(root) as db:
        db.execute("DELETE FROM sessions WHERE digest=?", (digest(previous),))
        db.execute("INSERT INTO sessions VALUES (?,?,?)",
                   (digest(token), identity(body.username, encoded), time.time() + 28800))
    response = JSONResponse({"user": body.username})
    response.set_cookie("aads_auth", token, secure=True, httponly=True, samesite="strict", max_age=28800)
    return response


if __name__ == "__main__":
    password = getpass.getpass("Password (at least 15 characters): ")
    if len(password) < 15:
        raise SystemExit("Password too short")
    print(PasswordHasher().hash(password))
