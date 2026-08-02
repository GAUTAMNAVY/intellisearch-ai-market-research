import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import Response
from jose import jwt, JWTError
from passlib.context import CryptContext

from app.config import settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def get_password_hash(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)


def create_access_token(
    data: dict[str, Any], expires_delta: Optional[timedelta] = None
) -> str:
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (
        expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def decode_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    except JWTError:
        return None


def generate_csrf_token() -> str:
    """Cryptographically random CSRF token (32 bytes → 64-char hex)."""
    return secrets.token_hex(32)


def set_auth_cookies(response: Response, jwt_token: str, csrf_token: str) -> None:
    """Set the httpOnly access cookie + readable CSRF cookie on `response`.

    - access_token: httpOnly, Secure (in prod), SameSite=Lax. Carries the JWT.
    - csrf_token:   non-httpOnly (JS reads it), SameSite=Lax. Double-submit pattern.
    """
    max_age = settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60

    response.set_cookie(
        key=settings.COOKIE_NAME,
        value=jwt_token,
        max_age=max_age,
        httponly=True,
        secure=settings.COOKIE_SECURE,
        samesite=settings.COOKIE_SAMESITE,
        path="/",
        domain=settings.COOKIE_DOMAIN or None,
    )
    response.set_cookie(
        key=settings.CSRF_COOKIE_NAME,
        value=csrf_token,
        max_age=max_age,
        httponly=False,                    # JS must read this
        secure=settings.COOKIE_SECURE,
        samesite=settings.COOKIE_SAMESITE,
        path="/",
        domain=settings.COOKIE_DOMAIN or None,
    )


def clear_auth_cookies(response: Response) -> None:
    """Clear both cookies — used on logout."""
    response.delete_cookie(settings.COOKIE_NAME, path="/", domain=settings.COOKIE_DOMAIN or None)
    response.delete_cookie(settings.CSRF_COOKIE_NAME, path="/", domain=settings.COOKIE_DOMAIN or None)
