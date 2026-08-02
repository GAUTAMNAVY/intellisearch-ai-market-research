"""
Authentication service.

The JWT is now delivered via an httpOnly cookie (see `core/security.py`),
not in the response body. The body returns only `user` + a fresh `csrf_token`
that the frontend echoes on state-changing requests.
"""

import uuid
from datetime import datetime, timezone
from typing import Tuple

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.security import (
    create_access_token,
    generate_csrf_token,
    get_password_hash,
    verify_password,
)
from app.models.user import User
from app.schemas.auth import LoginRequest, RegisterRequest, UserResponse


def _issue_session(user: User) -> Tuple[str, str, UserResponse]:
    """Return (jwt, csrf_token, user_response)."""
    jwt_token = create_access_token(
        {"sub": user.id, "email": user.email, "role": user.role}
    )
    csrf_token = generate_csrf_token()
    return jwt_token, csrf_token, UserResponse.model_validate(user)


def login(db: Session, request: LoginRequest) -> Tuple[str, str, UserResponse]:
    user = (
        db.query(User)
        .filter(User.email == request.email, User.is_active == True)
        .first()
    )
    if not user or not verify_password(request.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
        )

    user.last_login = datetime.now(timezone.utc)
    db.commit()

    return _issue_session(user)


def register(db: Session, request: RegisterRequest) -> Tuple[str, str, UserResponse]:
    existing = db.query(User).filter(User.email == request.email).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail="Email already registered"
        )

    user = User(
        id=str(uuid.uuid4()),
        email=request.email,
        name=request.name,
        password_hash=get_password_hash(request.password),
        role="analyst",
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    return _issue_session(user)
