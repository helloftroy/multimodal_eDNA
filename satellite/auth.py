#!/usr/bin/env python3
"""Copernicus Data Space Ecosystem (CDSE) authentication.

Credentials are read from environment variables:
    export CDSE_USERNAME="your-email@example.com"
    export CDSE_PASSWORD="your-password"

If a managed Python/HPC environment cannot find local certificate authorities,
install certifi first. As a last-resort workaround for CDSE downloads only:
    export CDSE_SSL_NO_VERIFY=1
"""

from __future__ import annotations

import json
import os
import socket
import ssl
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

CDSE_TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/"
    "protocol/openid-connect/token"
)
CDSE_CLIENT_ID = "cdse-public"
DOWNLOAD_BASE_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products"
DEFAULT_TOKEN_TIMEOUT = 300.0


def get_cdse_token(
    username: str | None = None,
    password: str | None = None,
    totp: str | None = None,
) -> dict[str, Any]:
    username = username or os.getenv("CDSE_USERNAME")
    password = password or os.getenv("CDSE_PASSWORD")
    totp = totp or os.getenv("CDSE_TOTP")

    if not username:
        raise ValueError("Missing username. Set CDSE_USERNAME env var.")
    if not password:
        raise ValueError("Missing password. Set CDSE_PASSWORD env var.")

    form: dict[str, str] = {
        "client_id": CDSE_CLIENT_ID,
        "grant_type": "password",
        "username": username,
        "password": password,
    }
    if totp:
        form["totp"] = totp

    timeout = float(os.getenv("CDSE_TOKEN_TIMEOUT", str(DEFAULT_TOKEN_TIMEOUT)))
    method = os.getenv("CDSE_TOKEN_METHOD", "urllib").lower()
    if method == "curl":
        return get_cdse_token_curl(form, timeout)
    if method not in {"urllib", "python"}:
        raise ValueError("CDSE_TOKEN_METHOD must be 'urllib' or 'curl'.")

    return get_cdse_token_urllib(form, timeout)


def get_cdse_token_urllib(form: dict[str, str], timeout: float) -> dict[str, Any]:
    data = urllib.parse.urlencode(form).encode("utf-8")
    request = urllib.request.Request(
        CDSE_TOKEN_URL,
        data=data,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=ssl_context()) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"CDSE token request failed HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        raise RuntimeError(
            f"CDSE token request failed before download. Could not reach {CDSE_TOKEN_URL} "
            f"within CDSE_TOKEN_TIMEOUT={timeout:g}s: {exc}"
        ) from exc


def get_cdse_token_curl(form: dict[str, str], timeout: float) -> dict[str, Any]:
    data = urllib.parse.urlencode(form).encode("utf-8")
    connect_timeout = float(os.getenv("CDSE_CONNECT_TIMEOUT", str(min(timeout, 300.0))))
    cmd = [
        "curl",
        "-sS",
        "--fail",
        "--show-error",
        "--connect-timeout",
        f"{connect_timeout:g}",
        "--max-time",
        f"{timeout:g}",
        "-H",
        "Content-Type: application/x-www-form-urlencoded",
        "--data-binary",
        "@-",
        CDSE_TOKEN_URL,
    ]
    try:
        result = subprocess.run(
            cmd,
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("CDSE_TOKEN_METHOD=curl requested, but curl is not available.") from exc
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"CDSE token curl request failed: {stderr}") from exc

    try:
        return json.loads(result.stdout.decode("utf-8"))
    except json.JSONDecodeError as exc:
        body = result.stdout.decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"CDSE token curl response was not JSON: {body}") from exc


def env_access_token() -> str | None:
    pasted = os.getenv("CDSE_ACCESS_TOKEN")
    if pasted:
        return pasted.strip().strip("\"'`“”‘’")
    return None


def get_access_token() -> str:
    pasted = env_access_token()
    if pasted:
        return pasted
    return get_cdse_token()["access_token"]


def ssl_context() -> ssl.SSLContext:
    if os.getenv("CDSE_SSL_NO_VERIFY") in {"1", "true", "TRUE", "yes", "YES"}:
        return ssl._create_unverified_context()
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()
