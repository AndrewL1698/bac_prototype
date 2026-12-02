"""(Re)start the demo app on Colab in one cell and print its link. Run it from the Colab UI so Secrets load:

    !git clone -q https://github.com/AndrewL1698/montage /content/bac_prototype 2>/dev/null
    %run /content/bac_prototype/scripts/start_app.py

It first switches the code to --branch and then loads that branch's own scripts (a fresh runtime starts on
main, and a kernel keeps scripts it already imported), so the branch's bootstrap always runs.
Bootstraps (Drive, branch, requirements, Secrets incl. the optional APP_PASSWORD), stops a running app,
starts the `app` job, and waits for the share link. This is a human-run convenience cell, so it waits up
to --wait seconds (default 120); if the link is not ready by then it prints the command to fetch it.
If the gradio.live link does not answer (Gradio's share relay is down: status.gradio.app), it starts a
Cloudflare quick tunnel (`tunnel` job, trycloudflare.com, no account) and prints that link instead.
--react (phase 24.1b) first builds the React app (`web_build` job: scripts/build_web.py) and serves it at /, with
the Gradio page at /simple. If the build fails, the app starts as usual and says so.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import runpy
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
REEXEC_ENV = "MONTAGE_START_REEXEC"
CLOUDFLARED = Path("/content/bin/cloudflared")
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/download/2026.11.2/cloudflared-linux-amd64"


def needs_reexec(changed: bool, env: dict) -> bool:
    """Re-run the freshly checked-out start_app.py once when switching branches changed it."""
    return changed and env.get(REEXEC_ENV) != "1"


def sync_branch(branch: str):
    """Check out `branch` with the bootstrap's git_sync, then reload the bootstrap module from disk.
    Returns (start_app.py changed on disk, the fresh colab_bootstrap module)."""
    me = Path(__file__).resolve()
    before = me.read_bytes()
    import colab_bootstrap
    colab_bootstrap.git_sync(branch)
    return me.read_bytes() != before, importlib.reload(colab_bootstrap)


def link_alive(url: str, timeout: float = 25.0) -> bool:
    """True if the link answers at all (the login page counts); False on a timeout or a 5xx from the relay."""
    try:
        urllib.request.urlopen(url, timeout=timeout).close()
        return True
    except urllib.error.HTTPError as e:
        return e.code < 500
    except OSError:
        return False


def tunnel_url(log: str) -> str | None:
    """The quick tunnel's link once cloudflared has connected to Cloudflare's edge, else None."""
    m = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", log)  # api.* shows up in error lines
    return m.group(0) if m and "Registered tunnel connection" in log else None


def _job_state(data_root: Path, user: str, name: str) -> str | None:
    try:
        return json.loads((data_root / "jobs" / user / f"{name}.json").read_text()).get("state")
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def start_tunnel(py: str, port: int, data_root: Path, user: str, deadline: float) -> str | None:
    """Expose the app through a Cloudflare quick tunnel; returns its link, or None if it is not up by deadline.
    shortcut: Connect Spotify only returns to *.gradio.live, so on this link upload a song instead."""
    if not CLOUDFLARED.exists():
        part = CLOUDFLARED.with_suffix(".part")
        part.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CLOUDFLARED_URL, part)
        part.chmod(0o755)
        os.replace(part, CLOUDFLARED)
    log = data_root / "logs" / user / "tunnel.log"
    state = None  # always launch once: status and log on Drive can be left over from a recycled runtime
    while time.time() < deadline:
        if state != "running":  # relaunch when it exits: quick tunnels from Colab IPs sometimes get a 429
            subprocess.run([py, str(REPO / "scripts" / "run_job.py"), "--name", "tunnel", "--force", "--",
                            str(CLOUDFLARED), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                           cwd=REPO, check=True, capture_output=True)
        time.sleep(3)
        url = tunnel_url(log.read_text(errors="replace")) if log.exists() else None
        if url:
            return url
        state = _job_state(data_root, user, "tunnel")
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="main")
    ap.add_argument("--user", default=None)
    ap.add_argument("--wait", type=float, default=120.0)
    ap.add_argument("--react", action="store_true", help="serve the React app at / (Gradio page at /simple)")
    args = ap.parse_args(argv)
    changed, colab_bootstrap = sync_branch(args.branch)
    if needs_reexec(changed, os.environ):
        os.environ[REEXEC_ENV] = "1"
        try:  # the new start_app.py parses the same sys.argv
            runpy.run_path(str(Path(__file__).resolve()), run_name="__main__")
        finally:
            os.environ.pop(REEXEC_ENV, None)
        return 0
    boot = ["--branch", args.branch] + (["--user", args.user] if args.user else [])
    if colab_bootstrap.main(boot):
        return 1
    data_root = Path(os.environ["MONTAGE_DATA_ROOT"])
    user = os.environ.get("MONTAGE_USER", "anon")
    deadline = time.time() + args.wait
    py = sys.executable
    # Fresh processes for everything else, so a git pull is always picked up (no stale imports here).
    while _job_state(data_root, user, "pip_install") == "running" and time.time() < deadline:
        time.sleep(2)
    react = []
    if args.react:
        subprocess.run([py, str(REPO / "scripts" / "run_job.py"), "--name", "web_build", "--force", "--",
                        py, str(REPO / "scripts" / "build_web.py")], cwd=REPO, check=True, capture_output=True)
        print("building the React app", end="", flush=True)
        while _job_state(data_root, user, "web_build") == "running" and time.time() < deadline:
            print(".", end="", flush=True)
            time.sleep(2)
        print()
        if _job_state(data_root, user, "web_build") == "done":
            react = ["--react"]
        else:
            print(f"The React build did not finish (!python {REPO}/scripts/job_status.py web_build): "
                  "starting the Gradio page at / instead.")
    for job in ("app", "tunnel"):
        subprocess.run([py, str(REPO / "scripts" / "job_stop.py"), job], cwd=REPO)
    url_file = data_root / "jobs" / user / "app.url"
    url_file.unlink(missing_ok=True)
    r = subprocess.run([py, str(REPO / "scripts" / "run_job.py"), "--name", "app", "--force", "--",
                        py, "-m", "montage.app.gradio_app", "--share", *react], cwd=REPO, capture_output=True,
                       text=True)
    if r.returncode:
        print(r.stdout, r.stderr)
        return 1
    print("starting the app", end="", flush=True)
    while not url_file.exists() and time.time() < deadline:
        print(".", end="", flush=True)
        time.sleep(2)
    print()
    share = url_file.read_text().strip() if url_file.exists() else None
    if share and not (share.startswith("https://") and link_alive(share)):  # http = local only: no share link made
        print("The gradio.live link does not answer (Gradio share links down? status.gradio.app). "
              "Starting a Cloudflare tunnel instead...")
        port = yaml.safe_load((REPO / "configs" / "default.yaml").read_text())["app"]["port"]
        url = start_tunnel(py, port, data_root, user, time.time() + args.wait)
        if not url:
            print(f"Tunnel not up. Check: !python {REPO}/scripts/job_status.py tunnel")
            return 1
        url_file.write_text(url + "\n")
    if os.environ.get("MONTAGE_APP_PASSWORD"):
        pw = f"on (username: {os.environ.get('MONTAGE_APP_USER') or 'montage'}, password: your APP_PASSWORD secret)"
    else:
        pw = "off (add a Colab Secret named APP_PASSWORD and rerun this cell to turn it on)"
    if url_file.exists():
        link = url_file.read_text().strip()
        print(f"APP LINK: {link}" + (f" (React app; the Gradio page is {link.rstrip('/')}/simple)" if react else "")
              + f"\npassword: {pw}\nKeep this Colab tab open while you use the app.")
    else:
        print(f"Still starting. In a minute run: !python {REPO}/scripts/job_status.py app")
    return 0


if __name__ == "__main__":
    rc = main()
    if rc:
        raise SystemExit(rc)
