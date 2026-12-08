"""Start the private diary:  python run.py"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
env = ROOT / ".env"
if env.exists():
    for line in env.read_text(encoding="utf-8-sig").splitlines():
        line = line.split(" #")[0].strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            if v.strip():
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
os.chdir(ROOT)

from diary.server import main  # noqa: E402  (after .env is loaded)

main()
