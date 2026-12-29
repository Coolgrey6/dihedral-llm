#!/usr/bin/env python3
"""Push, monitor, and pull outputs from a private Kaggle GPU job with zero browser clicks.

Examples:
  # Dry-run locally to inspect generated kernel files
  python3 scripts/run_kaggle_job.py --dry-run --keep-tmp --username yourname \
    --slug dihedral-smoke --cmd "nvidia-smi && pytest -q tests/test_e8_quant.py"

  # Live GPU smoke test (requires ~/.kaggle/kaggle.json)
  python3 scripts/run_kaggle_job.py --slug dihedral-smoke \
    --cmd "nvidia-smi && pytest -q tests/test_e8_quant.py"

  # Gated model benchmark using a Kaggle User Secret named HF
  python3 scripts/run_kaggle_job.py --slug dihedral-llama-bench --hf-secret HF \
    --cmd "python3 scripts/bench_e8_kernel.py --model meta-llama/Llama-3.1-8B-Instruct --codec e8p --bits 3 4 --out /kaggle/working/out.json"
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Optional


DEFAULT_KAGGLE_BIN = Path.home() / "Library" / "Python" / "3.9" / "bin" / "kaggle"
KAGGLE_JSON = Path.home() / ".kaggle" / "kaggle.json"
TERMINAL_STATUSES = ("complete", "error", "cancelacknowledged")


def find_kaggle_bin() -> Optional[str]:
    found = shutil.which("kaggle")
    if found:
        return found
    if DEFAULT_KAGGLE_BIN.is_file():
        return str(DEFAULT_KAGGLE_BIN)
    return None


def resolve_username(explicit: Optional[str], require_creds: bool) -> str:
    if explicit:
        return explicit.strip()

    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    env_key = os.environ.get("KAGGLE_KEY", "").strip()
    if env_user and (env_key or not require_creds):
        return env_user

    if KAGGLE_JSON.is_file():
        try:
            data = json.loads(KAGGLE_JSON.read_text(encoding="utf-8"))
            user = str(data.get("username", "")).strip()
            key = str(data.get("key", "")).strip()
            if user and (key or not require_creds):
                return user
        except Exception as exc:
            raise SystemExit(f"Failed to read {KAGGLE_JSON}: {exc}") from exc

    if require_creds:
        raise SystemExit(
            "Kaggle credentials not found.\n"
            "One-time setup (30 seconds):\n"
            "  1. Open https://www.kaggle.com/settings -> API -> Create New Token\n"
            "     (downloads kaggle.json).\n"
            "  2. Run:\n"
            "       mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json\n"
            "Or export KAGGLE_USERNAME and KAGGLE_KEY in your environment."
        )
    raise SystemExit("Pass --username <kaggle-user> when using --dry-run without ~/.kaggle/kaggle.json.")


def slug_to_title(slug: str) -> str:
    words = [w for w in re.split(r"[-_]+", slug.strip()) if w]
    return " ".join(w.capitalize() for w in words) or "Dihedral Auto Runner"


def build_local_bundle_b64(repo_root: Path) -> str:
    """Pack pyproject.toml, src/dihedral_llm, and scripts/pack_model_streaming.py into base64 tar.gz."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in ("pyproject.toml", "src/dihedral_llm", "scripts/pack_model_streaming.py"):
            p = repo_root / rel
            if p.exists():
                tar.add(str(p), arcname=rel, filter=lambda ti: None if ("__pycache__" in ti.name or ti.name.endswith(".pyc")) else ti)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_remote_script(
    repo_url: str,
    ref: str,
    cmd: str,
    hf_secret: Optional[str],
    bundle_b64: str = "",
) -> str:
    """Build the self-contained Python script pushed to Kaggle."""
    config = {
        "repo_url": repo_url,
        "ref": ref,
        "cmd": cmd,
        "hf_secret": hf_secret or "",
        "use_bundle": bool(bundle_b64),
    }
    cfg_json = json.dumps(config, indent=2)
    return f'''"""Auto-generated Kaggle GPU runner script (dihedral-llm/scripts/run_kaggle_job.py)."""

from __future__ import annotations

import base64
import datetime
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

CFG = json.loads({cfg_json!r})
BUNDLE_B64 = {bundle_b64!r}
WORK = Path("/kaggle/working")
REPO = Path("/tmp/dihedral-llm")
LOG_PATH = WORK / "job_stdout.log"
META_PATH = WORK / "job_meta.json"


def _log(msg: str, log_f) -> None:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S")
    line = f"[{{stamp}}] {{msg}}\\n"
    sys.stdout.write(line)
    sys.stdout.flush()
    log_f.write(line)
    log_f.flush()


def _stream(cmd, cwd, env, log_f) -> int:
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        shell=isinstance(cmd, str),
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log_f.write(line)
        log_f.flush()
    return int(proc.wait())


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    git_sha = ""
    gpu_info = ""
    exit_code = 1

    with LOG_PATH.open("w", encoding="utf-8") as log_f:
        try:
            _log(f"Starting job ref={{CFG['ref']!r}} repo={{CFG['repo_url']}}", log_f)

            # Record GPU hardware
            try:
                gpu_info = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                    text=True,
                    stderr=subprocess.STDOUT,
                ).strip()
                _log(f"GPUs:\\n{{gpu_info}}", log_f)
            except Exception as exc:
                gpu_info = f"unavailable: {{exc}}"
                _log(f"nvidia-smi unavailable: {{exc}}", log_f)

            # Optional Hugging Face login via Kaggle User Secrets (never logs token)
            hf_secret = CFG["hf_secret"]
            env["HF_LOGIN_OK"] = "0"
            if hf_secret:
                _log(f"Logging in to Hugging Face via Kaggle secret {{hf_secret!r}}...", log_f)
                try:
                    from kaggle_secrets import UserSecretsClient
                    from huggingface_hub import login

                    token = UserSecretsClient().get_secret(hf_secret)
                    login(token=token, add_to_git_credential=False)
                    env["HF_TOKEN"] = token
                    env["HF_LOGIN_OK"] = "1"
                    _log("Hugging Face login succeeded.", log_f)
                except Exception as exc:
                    _log(f"Warning: HF secret {{hf_secret!r}} unavailable in headless kernel ({{exc}})", log_f)

            # Extract embedded local bundle (keeps private GitHub repo private!) or clone git repo
            if CFG.get("use_bundle") and BUNDLE_B64:
                _log("Extracting embedded local dihedral-llm bundle...", log_f)
                REPO.mkdir(parents=True, exist_ok=True)
                raw = base64.b64decode(BUNDLE_B64.encode("ascii"))
                with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
                    tar.extractall(str(REPO))
                git_sha = "local-bundle"
            else:
                if not REPO.is_dir():
                    rc = _stream(["git", "clone", CFG["repo_url"], str(REPO)], WORK, env, log_f)
                    if rc != 0:
                        raise RuntimeError(f"git clone failed (exit {{rc}})")
                else:
                    rc = _stream(["git", "-C", str(REPO), "fetch", "--all", "--tags"], WORK, env, log_f)
                    if rc != 0:
                        raise RuntimeError(f"git fetch failed (exit {{rc}})")

                rc = _stream(["git", "-C", str(REPO), "checkout", CFG["ref"]], WORK, env, log_f)
                if rc != 0:
                    raise RuntimeError(f"git checkout {{CFG['ref']!r}} failed (exit {{rc}})")

                # Fast-forward if tracking a branch
                _stream(["git", "-C", str(REPO), "pull", "--ff-only"], WORK, env, log_f)

                git_sha = subprocess.check_output(
                    ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                    text=True,
                ).strip()
            _log(f"Checked out commit {{git_sha}}", log_f)

            # Install package editable
            _log("Installing dihedral-llm editable...", log_f)
            rc = _stream([sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO)], REPO, env, log_f)
            if rc != 0:
                raise RuntimeError(f"pip install -e . failed (exit {{rc}})")

            # Run user command inside repo
            _log(f"Running command: {{CFG['cmd']}}", log_f)
            exit_code = _stream(CFG["cmd"], REPO, env, log_f)
            _log(f"Command finished with exit_code={{exit_code}}", log_f)
        except Exception as exc:
            _log(f"Runner error: {{exc}}", log_f)
            exit_code = 1
        finally:
            elapsed = round(time.time() - t0, 2)
            meta = {{
                "repo_url": CFG["repo_url"],
                "ref": CFG["ref"],
                "git_sha": git_sha,
                "cmd": CFG["cmd"],
                "gpus": gpu_info,
                "exit_code": exit_code,
                "elapsed_sec": elapsed,
                "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            }}
            META_PATH.write_text(json.dumps(meta, indent=2) + "\\n", encoding="utf-8")
            _log(f"Wrote {{META_PATH}} (elapsed={{elapsed}}s, exit_code={{exit_code}})", log_f)

    if exit_code != 0:
        raise SystemExit(exit_code)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def render_remote_notebook(script_source: str) -> str:
    """Wrap the self-contained runner script as a clean single-cell Kaggle GPU notebook."""
    nb = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in script_source.splitlines()],
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    return json.dumps(nb, indent=2) + "\n"


def build_metadata(username: str, slug: str, title: str, kernel_type: str = "notebook") -> dict:
    code_file = "run_job.ipynb" if kernel_type == "notebook" else "run_job.py"
    return {
        "id": f"{username}/{slug}",
        "title": title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": kernel_type,
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": ["gpu"],
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def parse_status(raw: str) -> str:
    lowered = raw.lower()
    for state in TERMINAL_STATUSES:
        if f'status "{state}"' in lowered or f".{state}" in lowered or state in lowered:
            if state == "cancelacknowledged":
                return "cancelAcknowledged"
            return state
    if "queued" in lowered:
        return "queued"
    if "running" in lowered:
        return "running"
    return "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a command hands-off on a private Kaggle GPU kernel.")
    parser.add_argument("--slug", default="dihedral-auto-runner", help="Kaggle kernel slug (default: dihedral-auto-runner)")
    parser.add_argument("--title", default=None, help="Kernel title (auto-derived from --slug if omitted)")
    parser.add_argument("--cmd", required=True, help="Shell command to run inside the cloned repo on Kaggle GPU")
    parser.add_argument("--repo-url", default="https://github.com/Coolgrey6/dihedral-llm.git", help="Git repo URL to clone")
    parser.add_argument("--ref", default="main", help="Git branch, tag, or commit SHA (default: main)")
    parser.add_argument("--hf-secret", default=None, help="Optional Kaggle User Secret name for HF login (e.g. HF)")
    parser.add_argument("--username", default=None, help="Kaggle username (auto-detected from ~/.kaggle/kaggle.json)")
    parser.add_argument("--out-dir", default=None, help="Local output directory (default: runs/kaggle/<slug>)")
    parser.add_argument("--poll-sec", type=int, default=20, help="Polling interval in seconds (default: 20)")
    parser.add_argument("--timeout-min", type=int, default=120, help="Max wait time in minutes (default: 120)")
    parser.add_argument("--kernel-type", choices=["notebook", "script"], default="notebook",
                        help="Kaggle kernel format (default: notebook with GPU metadata)")
    parser.add_argument("--bundle-local", action="store_true",
                        help="Embed src/dihedral_llm + scripts/pack_model_streaming.py into private Kaggle script (no public GitHub clone needed)")
    parser.add_argument("--no-wait", action="store_true", help="Push job and exit immediately without polling")
    parser.add_argument("--dry-run", action="store_true", help="Generate staging files without calling Kaggle API")
    parser.add_argument("--keep-tmp", action="store_true", help="Preserve temporary staging directory")
    args = parser.parse_args()

    slug = args.slug.strip()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug):
        raise SystemExit(f"Invalid --slug {slug!r}: use lowercase letters, digits, and hyphens.")

    username = resolve_username(args.username, require_creds=not args.dry_run)
    title = args.title.strip() if args.title else slug_to_title(slug)
    kernel_ref = f"{username}/{slug}"
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / "kaggle" / slug

    stage_dir = Path(tempfile.mkdtemp(prefix=f"kaggle-job-{slug}-"))
    try:
        meta = build_metadata(username, slug, title, kernel_type=args.kernel_type)
        meta_file = stage_dir / "kernel-metadata.json"
        bundle_b64 = build_local_bundle_b64(Path(__file__).resolve().parents[1]) if args.bundle_local else ""
        script_src = render_remote_script(args.repo_url, args.ref, args.cmd, args.hf_secret, bundle_b64=bundle_b64)
        code_file = stage_dir / meta["code_file"]
        meta_file.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        if args.kernel_type == "notebook":
            code_file.write_text(render_remote_notebook(script_src), encoding="utf-8")
        else:
            code_file.write_text(script_src, encoding="utf-8")

        if args.dry_run:
            print(f"[dry-run] kernel_ref: {kernel_ref}")
            print(f"[dry-run] staging_dir: {stage_dir}")
            print(f"[dry-run] kernel-metadata.json:\n{meta_file.read_text(encoding='utf-8')}")
            if not args.keep_tmp:
                shutil.rmtree(stage_dir, ignore_errors=True)
            return 0

        kaggle_bin = find_kaggle_bin()
        if not kaggle_bin:
            raise SystemExit(
                "kaggle CLI not found. Install with: python3 -m pip install --user kaggle"
            )

        print(f"Pushing {kernel_ref} (ref={args.ref}, gpu=True, private=True)...")
        push = subprocess.run([kaggle_bin, "kernels", "push", "-p", str(stage_dir)], text=True, capture_output=True)
        sys.stdout.write(push.stdout)
        if push.stderr:
            sys.stderr.write(push.stderr)
        if push.returncode != 0:
            return push.returncode

        if args.no_wait:
            print(f"Pushed without waiting. Check status with:\n  {kaggle_bin} kernels status {kernel_ref}")
            return 0

        deadline = time.time() + args.timeout_min * 60
        last_raw = ""
        last_print_t = 0.0
        final_state = "timeout"
        while time.time() < deadline:
            st = subprocess.run([kaggle_bin, "kernels", "status", kernel_ref], text=True, capture_output=True)
            raw = (st.stdout + "\n" + st.stderr).strip()
            first_line = raw.splitlines()[0] if raw else ""
            state = parse_status(raw)
            now = time.time()
            if first_line != last_raw or (now - last_print_t) >= 300.0:
                print(f"[{time.strftime('%H:%M:%S')}] {kernel_ref}: {first_line or state}", flush=True)
                last_raw = first_line
                last_print_t = now
            if state in ("complete", "error", "cancelAcknowledged"):
                final_state = state
                break
            time.sleep(max(5, args.poll_sec))

        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading outputs to {out_dir}...")
        dl = subprocess.run(
            [kaggle_bin, "kernels", "output", kernel_ref, "-p", str(out_dir)],
            text=True,
            capture_output=True,
        )
        sys.stdout.write(dl.stdout)
        if dl.stderr:
            sys.stderr.write(dl.stderr)

        files = sorted(p for p in out_dir.rglob("*") if p.is_file())
        print(f"Downloaded {len(files)} file(s) into {out_dir}:")
        for p in files:
            print(f"  - {p} ({p.stat().st_size} bytes)")

        log_file = out_dir / "job_stdout.log"
        if log_file.is_file():
            lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = lines[-40:]
            print("\n=== job_stdout.log (tail) ===")
            print("\n".join(tail))

        meta_out = out_dir / "job_meta.json"
        if meta_out.is_file():
            print("\n=== job_meta.json ===")
            print(meta_out.read_text(encoding="utf-8"))

        if final_state == "complete":
            return 0
        print(f"Job ended with state={final_state}", file=sys.stderr)
        return 1
    finally:
        if not args.dry_run and not args.keep_tmp:
            shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
