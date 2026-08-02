from datetime import datetime

from pydantic import BaseModel, EmailStr


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class RegisterRequest(BaseModel):
    email: EmailStr
    name: str
    password: str


class UserResponse(BaseModel):
    id: str
    email: str
    name: str
    role: str
    created_at: datetime

    class Config:
        from_attributes = True


class AuthResponse(BaseModel):
    """Body returned on login/register.

    The JWT itself is delivered via httpOnly cookie and not present here —
    the frontend never sees it. Only `csrf_token` is exposed so the SPA
    can echo it on state-changing requests.
    """
    user: UserResponse
    csrf_token: str


class CsrfResponse(BaseModel):
    csrf_token: str
