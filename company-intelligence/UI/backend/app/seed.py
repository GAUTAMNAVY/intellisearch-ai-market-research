import uuid
from sqlalchemy.orm import Session
from app.models.user import User
from app.core.security import get_password_hash

DEFAULT_USERS = [
    {
        "email": "admin@company-intel.com",
        "name": "Admin User",
        "password": "admin123",
        "role": "admin",
    },
    {
        "email": "analyst@company-intel.com",
        "name": "Demo Analyst",
        "password": "analyst123",
        "role": "analyst",
    },
]


def seed_database(db: Session) -> None:
    for user_data in DEFAULT_USERS:
        existing = db.query(User).filter(User.email == user_data["email"]).first()
        if not existing:
            user = User(
                id=str(uuid.uuid4()),
                email=user_data["email"],
                name=user_data["name"],
                password_hash=get_password_hash(user_data["password"]),
                role=user_data["role"],
                is_active=True,
            )
            db.add(user)
    db.commit()
