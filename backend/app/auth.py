"""Password hashing and signed JWT helpers using Python's standard library."""

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import dataclass

from dotenv import load_dotenv

from .database import PROJECT_ROOT


load_dotenv(PROJECT_ROOT / ".env")

JWT_ISSUER = "intellihire"
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = 15
SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32


class AuthConfigurationError(RuntimeError):
    pass


class InvalidTokenError(ValueError):
    pass


@dataclass(frozen=True)
class TokenClaims:
    user_id: int
    role: str
    jti: str
    issued_at: int
    expires_at: int


def _jwt_secret() -> bytes:
    secret = os.getenv("JWT_SECRET_KEY", "")
    if len(secret.encode("utf-8")) < 32:
        raise AuthConfigurationError(
            "JWT_SECRET_KEY must be configured with at least 32 bytes"
        )
    return secret.encode("utf-8")


def access_token_lifetime() -> int:
    try:
        minutes = int(os.getenv("JWT_ACCESS_TOKEN_MINUTES", str(ACCESS_TOKEN_MINUTES)))
    except ValueError as exc:
        raise AuthConfigurationError("JWT_ACCESS_TOKEN_MINUTES must be an integer") from exc
    if not 5 <= minutes <= 120:
        raise AuthConfigurationError("JWT_ACCESS_TOKEN_MINUTES must be between 5 and 120")
    return minutes * 60


def _b64encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _b64decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + ("=" * (-len(value) % 4)))


def hash_password(password: str) -> str:
    if not 12 <= len(password) <= 128:
        raise ValueError("Password must contain between 12 and 128 characters")
    salt = secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=SCRYPT_DKLEN,
        maxmem=128 * 1024 * 1024,
    )
    return "scrypt${}${}${}${}${}".format(
        SCRYPT_N,
        SCRYPT_R,
        SCRYPT_P,
        salt.hex(),
        derived.hex(),
    )


def verify_password(password: str, encoded_hash: str | None) -> bool:
    if not encoded_hash:
        return False
    try:
        algorithm, n_text, r_text, p_text, salt_hex, digest_hex = encoded_hash.split("$")
        if algorithm != "scrypt":
            return False
        n, r, p = int(n_text), int(r_text), int(p_text)
        if n < 2**14 or n > 2**18 or n & (n - 1) or r > 16 or p > 4:
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
            maxmem=128 * 1024 * 1024,
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError, MemoryError):
        return False


def hash_setup_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_access_token(user_id: int, role: str) -> tuple[str, TokenClaims]:
    now = int(time.time())
    expires_at = now + access_token_lifetime()
    claims = TokenClaims(
        user_id=user_id,
        role=role,
        jti=secrets.token_hex(24),
        issued_at=now,
        expires_at=expires_at,
    )
    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    payload = {
        "iss": JWT_ISSUER,
        "sub": str(user_id),
        "role": role,
        "iat": now,
        "exp": expires_at,
        "jti": claims.jti,
    }
    signing_input = f"{_b64encode(json.dumps(header, separators=(',', ':')).encode())}.{_b64encode(json.dumps(payload, separators=(',', ':')).encode())}"
    signature = hmac.new(_jwt_secret(), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64encode(signature)}", claims


def decode_access_token(token: str) -> TokenClaims:
    if len(token) > 4096:
        raise InvalidTokenError("Invalid token")
    try:
        header_part, payload_part, signature_part = token.split(".")
        header = json.loads(_b64decode(header_part))
        payload = json.loads(_b64decode(payload_part))
        signature = _b64decode(signature_part)
    except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise InvalidTokenError("Invalid token") from exc

    if not isinstance(header, dict) or header.get("alg") != JWT_ALGORITHM or header.get("typ") != "JWT":
        raise InvalidTokenError("Invalid token")
    signing_input = f"{header_part}.{payload_part}"
    expected_signature = hmac.new(
        _jwt_secret(), signing_input.encode("ascii"), hashlib.sha256
    ).digest()
    if not hmac.compare_digest(signature, expected_signature):
        raise InvalidTokenError("Invalid token")

    now = int(time.time())
    try:
        subject = payload["sub"]
        issued_at = payload["iat"]
        expires_at = payload["exp"]
        role = payload["role"]
        jti = payload["jti"]
    except (TypeError, KeyError) as exc:
        raise InvalidTokenError("Invalid token") from exc

    if (
        not isinstance(payload, dict)
        or payload.get("iss") != JWT_ISSUER
        or not isinstance(subject, str)
        or not subject.isdigit()
        or int(subject) < 1
        or type(issued_at) is not int
        or type(expires_at) is not int
        or expires_at <= now
        or issued_at > now + 30
        or expires_at - issued_at > 7200
        or not isinstance(role, str)
        or role not in {"candidate", "recruiter"}
        or not isinstance(jti, str)
        or not 32 <= len(jti) <= 64
    ):
        raise InvalidTokenError("Invalid token")

    return TokenClaims(
        user_id=int(subject),
        role=role,
        jti=jti,
        issued_at=issued_at,
        expires_at=expires_at,
    )
