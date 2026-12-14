import subprocess
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

SSH_TARGET = "user@autobin"
REMOTE_DIR = "~/autobin-docker"
OUT_DIR = Path.home() / "Desktop"

JOBS = {
    "postgres.sql": r"""docker compose exec -T db sh -c 'pg_dump -U "$POSTGRES_USER" "$POSTGRES_DB"'""",
    "bookstack_db.sql": r"""docker compose exec -T bookstack_db sh -c 'mariadb-dump -uroot -p"$MARIADB_ROOT_PASSWORD" --single-transaction "$MARIADB_DATABASE"'""",
    "bookstack_config.tar.gz": "docker compose exec -T bookstack tar czf - --exclude=./log -C /config .",
}


def main():
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    zip_path = OUT_DIR / f"autobin-backup_{stamp}.zip"

    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for name, cmd in JOBS.items():
            print(f"Pobieram {name} ...")
            path = Path(tmp) / name
            with open(path, "wb") as f:
                subprocess.run(
                    ["ssh", SSH_TARGET, f"cd {REMOTE_DIR} && {cmd}"],
                    stdout=f,
                    check=True,
                )
            size = path.stat().st_size
            if size == 0:
                raise RuntimeError(f"{name} jest pusty, backup nieudany")
            print(f"  OK ({size / 1024 / 1024:.1f} MB)")
            files.append(path)

        print("Pakuję do zipa ...")
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, p.name)

    print(f"\nGotowe: {zip_path}")


if __name__ == "__main__":
    main()