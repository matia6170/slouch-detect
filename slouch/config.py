"""Settings from config.toml, laid over the defaults in config.example.toml."""

import tomllib
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parent.parent
RECORDINGS = ROOT / "recordings"
RESULTS = ROOT / "results"


def load(path=ROOT / "config.toml"):
    if not path.exists():
        raise SystemExit(f"{path} is missing. Copy config.example.toml to config.toml and edit it.")
    config = tomllib.loads((ROOT / "config.example.toml").read_text())
    for section, values in tomllib.loads(path.read_text()).items():
        config.setdefault(section, {}).update(values)
    return config


def stream_url(camera):
    """The stream address with the username and password added, if there are any."""
    if not camera["username"]:
        return camera["url"]
    parts = urlsplit(camera["url"])
    login = f"{quote(camera['username'], safe='')}:{quote(camera['password'], safe='')}"
    return urlunsplit(parts._replace(netloc=f"{login}@{parts.netloc}"))
