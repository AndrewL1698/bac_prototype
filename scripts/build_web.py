"""Build the React app (web/ -> web/dist) for the Gradio app to serve at / (phase 24.1b, app.react_ui).

    python scripts/build_web.py            # on Colab start_app.py --react runs it as the `web_build` job

Skips the build when web/dist was built from the same sources. Vite needs Node 20.19+; if the machine's Node is
missing or older (Colab), a pinned Node 22 is downloaded to /content/bin/node once (like cloudflared).
Needs no GPU and takes about a minute the first time (npm ci), seconds after.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
STAMP = WEB / "dist" / ".sources"
NODE = "v22.23.5"
NODE_DIR = Path("/content/bin/node")


def sources_hash() -> str:
    h = hashlib.sha256()
    for p in sorted(WEB.rglob("*")):
        rel = p.relative_to(WEB)
        if p.is_file() and rel.parts[0] not in ("node_modules", "dist"):
            h.update(str(rel).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def node_ok(node: str | None) -> bool:
    if not node:
        return False
    out = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip().lstrip("v")
    major, minor = (int(x) for x in out.split(".")[:2])
    return (major, minor) >= (20, 19)


def node_bin() -> Path:
    """The folder holding node and npm: the machine's own if new enough, else a downloaded Node 22."""
    if node_ok(shutil.which("node")):
        return Path(shutil.which("node")).parent
    if not (NODE_DIR / "bin" / "node").exists():
        name = f"node-{NODE}-linux-x64"
        tgz = NODE_DIR.parent / f"{name}.tar.xz"
        tgz.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading Node {NODE}", flush=True)
        urllib.request.urlretrieve(f"https://nodejs.org/dist/{NODE}/{name}.tar.xz", tgz)
        with tarfile.open(tgz) as t:
            t.extractall(NODE_DIR.parent, filter="tar")
        os.replace(NODE_DIR.parent / name, NODE_DIR)
        tgz.unlink()
    return NODE_DIR / "bin"


def main() -> int:
    want = sources_hash()
    if (WEB / "dist" / "index.html").exists() and STAMP.exists() and STAMP.read_text() == want:
        print("web/dist is up to date", flush=True)
        return 0
    env = {**os.environ, "PATH": f"{node_bin()}{os.pathsep}{os.environ['PATH']}"}
    npm = shutil.which("npm", path=env["PATH"])  # npm.cmd on Windows
    for args in (["ci", "--no-audit", "--no-fund"], ["run", "build"]):
        print("$ npm", " ".join(args), flush=True)
        subprocess.run([npm, *args], cwd=WEB, env=env, check=True)
    STAMP.write_text(want)
    print("built web/dist", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
