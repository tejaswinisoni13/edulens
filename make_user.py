"""
Create an EduLens account for .streamlit/secrets.toml.

Usage:   python make_user.py
It asks for a username, display name, role and password (typed twice, hidden), then prints a TOML block
containing only a salted PBKDF2-SHA256 hash. The password itself is never stored or printed. You can let the
script append the block to .streamlit/secrets.toml, or paste it there yourself.

Student accounts are linked to ONE student ID (the id_student number in the OULAD data). That link is the only
thing that lets a student open a profile, and it is the only profile they can open. A Student account cannot
also hold a faculty role.
"""
import getpass
import hashlib
import os
import re
import sys
from pathlib import Path

# keep in sync with ROLES in app.py
ROLES = ["Faculty", "Student", "Admin", "Faculty Member", "Course Coordinator"]
ITERATIONS = 600_000
SECRETS = Path(".streamlit") / "secrets.toml"


def make_hash(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${digest.hex()}"


def build_block(username: str, name: str, roles: list, password_hash: str, student_id=None) -> str:
    role_list = ", ".join(f'"{r}"' for r in roles)
    lines = [f"[edulens.users.{username}]", f'name = "{name}"', f"roles = [{role_list}]"]
    if student_id is not None:
        lines.append(f"student_id = {int(student_id)}")
    lines.append(f'password_hash = "{password_hash}"')
    return "\n".join(lines)


def username_exists(username: str, path: Path = SECRETS) -> bool:
    if not path.exists():
        return False
    return f"[edulens.users.{username}]" in path.read_text(encoding="utf-8")


def main():
    username = input("Username (letters, digits, underscore): ").strip().lower()
    if not re.fullmatch(r"[a-z0-9_]{3,32}", username):
        sys.exit("Username must be 3-32 characters: lowercase letters, digits or underscore.")
    if username_exists(username):
        sys.exit(f"The username '{username}' already exists in {SECRETS}. Choose another one.")
    name = input("Display name (e.g. Prof. Sharma): ").strip().replace('"', "") or username
    print("Roles:", ", ".join(f"{i + 1} = {r}" for i, r in enumerate(ROLES)))
    picks = input("Role numbers for this account, comma separated [1]: ").strip() or "1"
    try:
        roles = [ROLES[int(p) - 1] for p in picks.split(",")]
    except (ValueError, IndexError):
        sys.exit("Invalid role selection.")
    if len(set(roles)) != len(roles):
        sys.exit("Each role can be chosen only once.")
    student_id = None
    if "Student" in roles:
        if len(roles) > 1:
            sys.exit("A Student account cannot also have a faculty role. Create a separate faculty account.")
        raw = input("Student ID (the id_student number from the OULAD data): ").strip()
        if not raw.isdigit():
            sys.exit("Student ID must be a whole number, for example 11391.")
        student_id = int(raw)
    pw = getpass.getpass("Password (min 10 characters): ")
    if len(pw) < 10:
        sys.exit("Password must be at least 10 characters.")
    if pw != getpass.getpass("Repeat password: "):
        sys.exit("Passwords do not match.")
    block = build_block(username, name, roles, make_hash(pw), student_id)
    print("\n# Add this to .streamlit/secrets.toml (one [edulens.users.<name>] block per account)\n")
    print(block)
    if input(f"\nAppend this block to {SECRETS} now? [Y/n]: ").strip().lower() in ("", "y", "yes"):
        SECRETS.parent.mkdir(exist_ok=True)
        existing = SECRETS.read_text(encoding="utf-8") if SECRETS.exists() else ""
        with open(SECRETS, "a", encoding="utf-8") as fh:
            fh.write(("\n" if existing and not existing.endswith("\n") else "") + ("\n" if existing else "") + block + "\n")
        print(f"Saved to {SECRETS}. Keep this file out of git.")
    else:
        print("Not saved. Paste the block above into .streamlit/secrets.toml yourself.")


if __name__ == "__main__":
    main()
