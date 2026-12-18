import os
import secrets
from pathlib import Path

path = Path(".env")
if not path.exists():
    with os.fdopen(
        os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w"
    ) as out:
        for name in (
            "TOKEN_ALICE",
            "TOKEN_BORIS",
            "TOKEN_OLGA",
            "TOKEN_ANTON",
            "INTERNAL_KEY",
            "DB_PASSWORD",
        ):
            print(name + "=" + secrets.token_hex(24), file=out)
