import importlib
import json
import os
import sys
import tarfile
import tempfile
import types
import urllib.request
from pathlib import Path

PROTO_API = "https://api.github.com/repos/hytech-racing/HT_proto/releases/latest"
PROTO_ASSET = "python_hytech_msgs_proto_lib.tar.gz"
PROTO_CACHE = Path.home() / ".cache" / "hytech_proto"

CAN_API = "https://api.github.com/repos/hytech-racing/HT_CAN/releases/tags/{tag}"
CAN_ASSET = "python_proto_lib.tar.gz"
CAN_CACHE = Path.home() / ".cache" / "hytech_can"


def _release(api_url: str, asset: str) -> tuple[str, str]:
    req = urllib.request.Request(api_url, headers={"Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read())
    for a in data["assets"]:
        if a["name"] == asset:
            return data["tag_name"], a["browser_download_url"]
    raise FileNotFoundError(f"{asset} not found in release {data['tag_name']}")


def _fetch(url: str, dest: Path, tag: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        path = tmp.name
    try:
        urllib.request.urlretrieve(url, path)
        with tarfile.open(path, "r:gz") as tar:
            tar.extractall(dest, filter="data")
    finally:
        os.unlink(path)
    (dest / ".version").write_text(tag)


def _version(dest: Path) -> str | None:
    f = dest / ".version"
    return f.read_text().strip() if f.exists() else None


def _import(lib_dir: Path, name: str, modules: list[str]) -> types.ModuleType:
    if str(lib_dir) not in sys.path:
        sys.path.insert(0, str(lib_dir))
    mod = types.ModuleType(name)
    for m in modules:
        setattr(mod, m, importlib.import_module(m))
    return mod


def load_proto() -> types.ModuleType:
    tag, url = _release(PROTO_API, PROTO_ASSET)
    if _version(PROTO_CACHE) != tag:
        _fetch(url, PROTO_CACHE, tag)
    return _import(PROTO_CACHE / "python_hytech_msgs_proto_lib", "hytech_proto", ["hytech_msgs_pb2"])


def load_can(tag: int) -> types.ModuleType:
    dest = CAN_CACHE / str(tag)
    if _version(dest) != str(tag):
        release, url = _release(CAN_API.format(tag=tag), CAN_ASSET)
        _fetch(url, dest, release)
    return _import(dest / "python_can_lib", "hytech_can", ["hytech_pb2"])
