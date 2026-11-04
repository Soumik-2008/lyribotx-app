"""
LyriBotix - Auth Routes
POST /auth/signup
POST /auth/login
GET  /auth/me
"""
import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pymongo.errors import DuplicateKeyError

from app.config import get_settings
from app.database import get_db
from app.dependencies import get_current_user
from app.schemas.schemas import LoginRequest, SignupRequest, TokenResponse, UserPublic
from app.services.auth_service import create_access_token, hash_password, verify_password
from app.middleware.rate_limiter import rate_limit
from app.utils.helpers import new_id

logger = logging.getLogger("lyribotix.auth")
router = APIRouter()
settings = get_settings()

_DUMMY_HASH = hash_password("lyribotix-timing-safety-placeholder")


@router.post("/signup", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def signup(
    payload: SignupRequest,
    request: Request,
    db=Depends(get_db),
):
    rate_limit("signup", settings.RATE_LIMIT_LOGIN, 60)(request)

    new_user = {
        "_id":             new_id(),
        "name":            payload.name,
        "email":           payload.email.lower(),
        "hashed_password": hash_password(payload.password),
        "created_at":      datetime.now(timezone.utc),
    }
    try:
        await db.users.insert_one(new_user)
    except DuplicateKeyError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )
    token = create_access_token(new_user["_id"])
    logger.info("New user registered: %s", new_user["email"])
    return TokenResponse(
        access_token=token,
        user=UserPublic(
            id=new_user["_id"],
            name=new_user["name"],
            email=new_user["email"],
            created_at=new_user["created_at"],
        ),
    )


@router.post("/login", response_model=TokenResponse)
async def login(
    payload: LoginRequest,
    request: Request,
    db=Depends(get_db),
):
    rate_limit("login", settings.RATE_LIMIT_LOGIN, 60)(request)

    user = await db.users.find_one({"email": payload.email.lower()})

    # Always run the bcrypt comparison, even for a nonexistent account,
    # so response time doesn't leak whether the email is registered.
    hashed = user["hashed_password"] if user else _DUMMY_HASH
    password_ok = verify_password(payload.password, hashed)

    if not user or not password_ok:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token = create_access_token(str(user["_id"]))
    logger.info("User logged in: %s", user["email"])
    return TokenResponse(
        access_token=token,
        user=UserPublic(
            id=str(user["_id"]),
            name=user["name"],
            email=user["email"],
            created_at=user["created_at"],
        ),
    )


@router.get("/me", response_model=UserPublic)
async def me(current_user=Depends(get_current_user)):
    return UserPublic(
        id=str(current_user["_id"]),
        name=current_user["name"],
        email=current_user["email"],
        created_at=current_user["created_at"],
    )
