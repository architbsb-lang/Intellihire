"""Admin CLI to issue one-time password setup tokens for legacy users."""

import argparse
from datetime import datetime, timedelta, timezone
import secrets

from sqlalchemy import func

from .auth import hash_setup_token
from .database import SessionLocal
from .models import AccountSetupToken, User


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--email", required=True, help="Existing account email")
    parser.add_argument("--valid-hours", type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.valid_hours <= 72:
        parser.error("--valid-hours must be between 1 and 72")

    db = SessionLocal()
    try:
        user = db.query(User).filter(func.lower(User.email) == args.email.strip().lower()).first()
        if user is None:
            raise SystemExit("No account found for that email.")
        if user.password_hash:
            raise SystemExit("That account already has a password; no setup token was issued.")

        raw_token = secrets.token_urlsafe(32)
        expires_at = datetime.now(timezone.utc) + timedelta(hours=args.valid_hours)
        token_row = db.query(AccountSetupToken).filter(
            AccountSetupToken.user_id == user.id
        ).first()
        if token_row is None:
            token_row = AccountSetupToken(
                user_id=user.id,
                token_hash=hash_setup_token(raw_token),
                expires_at=expires_at,
            )
            db.add(token_row)
        else:
            token_row.token_hash = hash_setup_token(raw_token)
            token_row.expires_at = expires_at
            token_row.used_at = None
        db.commit()
        # The one-time secret is emitted only to the operator running this CLI.
        print(raw_token)
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    main()
