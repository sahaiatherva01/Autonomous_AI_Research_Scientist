"""
Supabase Auth integration - signup/login proxy to Supabase, plus a FastAPI
dependency that verifies the JWT on protected routes.
"""
from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import jwt, JWTError
from pydantic import BaseModel, EmailStr
from supabase import Client, create_client

from config import settings, get_logger

logger = get_logger(__name__)


@lru_cache
def get_supabase() -> Client:
    return create_client(settings.supabase_url, settings.supabase_anon_key)


@lru_cache
def get_supabase_admin() -> Client:
    return create_client(settings.supabase_url, settings.supabase_service_role_key)


class SignUpRequest(BaseModel):
    email: EmailStr
    password: str
    full_name: str | None = None


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str | None = None
    token_type: str = "bearer"


class CurrentUser(BaseModel):
    id: str
    email: str
    full_name: str | None = None


_bearer = HTTPBearer(auto_error=False)


def _decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, settings.supabase_jwt_secret, algorithms=["HS256"], audience="authenticated")
    except JWTError as exc:
        raise HTTPException(status_code=401, detail=f"invalid token: {exc}") from exc


async def get_current_user(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> CurrentUser:
    if creds is None:
        raise HTTPException(status_code=401, detail="missing bearer token")
    payload = _decode_token(creds.credentials)
    return CurrentUser(
        id=payload["sub"], email=payload.get("email", ""),
        full_name=(payload.get("user_metadata") or {}).get("full_name"),
    )


router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/signup", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def sign_up(payload: SignUpRequest):
    client = get_supabase()
    try:
        result = client.auth.sign_up({
            "email": payload.email, "password": payload.password,
            "options": {"data": {"full_name": payload.full_name}},
        })
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if result.session is None:
        raise HTTPException(status_code=202, detail="check your email to confirm signup")

    return TokenResponse(access_token=result.session.access_token, refresh_token=result.session.refresh_token)


@router.post("/login", response_model=TokenResponse)
async def login(payload: LoginRequest):
    client = get_supabase()
    try:
        result = client.auth.sign_in_with_password({"email": payload.email, "password": payload.password})
    except Exception as exc:
        raise HTTPException(status_code=401, detail="invalid email or password") from exc

    return TokenResponse(access_token=result.session.access_token, refresh_token=result.session.refresh_token)


@router.get("/me", response_model=CurrentUser)
async def me(current_user: CurrentUser = Depends(get_current_user)):
    return current_user
