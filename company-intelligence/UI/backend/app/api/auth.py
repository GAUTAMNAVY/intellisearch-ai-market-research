from fastapi import APIRouter, Depends, Response
from sqlalchemy.orm import Session

from app.config import settings
from app.core.dependencies import get_current_user
from app.core.security import (
    clear_auth_cookies,
    generate_csrf_token,
    set_auth_cookies,
)
from app.database import get_db
from app.models.user import User
from app.schemas.auth import (
    AuthResponse,
    CsrfResponse,
    LoginRequest,
    RegisterRequest,
    UserResponse,
)
from app.services import auth_service

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=AuthResponse)
def login(request: LoginRequest, response: Response, db: Session = Depends(get_db)):
    jwt_token, csrf_token, user = auth_service.login(db, request)
    set_auth_cookies(response, jwt_token, csrf_token)
    return AuthResponse(user=user, csrf_token=csrf_token)


@router.post("/register", response_model=AuthResponse)
def register(
    request: RegisterRequest, response: Response, db: Session = Depends(get_db)
):
    jwt_token, csrf_token, user = auth_service.register(db, request)
    set_auth_cookies(response, jwt_token, csrf_token)
    return AuthResponse(user=user, csrf_token=csrf_token)


@router.post("/logout")
def logout(response: Response):
    clear_auth_cookies(response)
    return {"status": "logged_out"}


@router.get("/csrf", response_model=CsrfResponse)
def issue_csrf(response: Response):
    """Issue a CSRF token for unauthenticated state-changing requests.

    Returns a fresh token and sets it as a (non-httpOnly) cookie so the
    frontend can use the double-submit pattern even pre-login.
    """
    token = generate_csrf_token()
    response.set_cookie(
        key=settings.CSRF_COOKIE_NAME,
        value=token,
        max_age=3600,
        httponly=False,
        secure=settings.COOKIE_SECURE,
        samesite=settings.COOKIE_SAMESITE,
        path="/",
        domain=settings.COOKIE_DOMAIN or None,
    )
    return CsrfResponse(csrf_token=token)


@router.get("/me", response_model=UserResponse)
def me(current_user: User = Depends(get_current_user)):
    return UserResponse.model_validate(current_user)
