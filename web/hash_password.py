"""CLI helper to generate a bcrypt password hash and session secret for web/.env."""

from __future__ import annotations

import argparse
import getpass
import secrets

from auth import hash_password


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate WEB_AUTH_PASSWORD_HASH and WEB_SESSION_SECRET for Wintermute Web."
    )
    parser.add_argument("--password", help="Password to hash (omit for interactive prompt)")
    args = parser.parse_args()

    pwd = args.password
    if not pwd:
        pwd = getpass.getpass("Passwort für Web-Login eingeben: ")
        confirm = getpass.getpass("Passwort bestätigen: ")
        if pwd != confirm:
            raise SystemExit("Fehler: Passwörter stimmen nicht überein.")
    if len(pwd) < 8:
        raise SystemExit("Fehler: Passwort muss mindestens 8 Zeichen lang sein.")

    pw_hash = hash_password(pwd)
    session_secret = secrets.token_urlsafe(48)
    print(f"WEB_AUTH_PASSWORD_HASH={pw_hash}")
    print(f"WEB_SESSION_SECRET={session_secret}")


if __name__ == "__main__":
    main()
