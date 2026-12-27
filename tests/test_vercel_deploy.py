"""Contract tests for the Vercel deployment configuration.

A bad entrypoint or missing static build step only shows up on Vercel itself,
so assert the local config and build helper here instead.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from app.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def test_vercel_json_configures_the_fastapi_function() -> None:
    config = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))
    function = config["functions"]["app/main.py"]
    assert 0 < function["maxDuration"] <= 300
    assert "tests/**" in function["excludeFiles"]


def test_pyproject_declares_vercel_entrypoint_and_build_step() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    tool = pyproject["tool"]["vercel"]
    assert tool["entrypoint"] == "app.main:app"
    assert tool["scripts"]["build"] == "python scripts/vercel_build.py"
    assert (ROOT / "scripts" / "vercel_build.py").is_file()


def test_vercel_build_copies_the_web_client(tmp_path: Path) -> None:
    from scripts.vercel_build import build_static_dir

    src = tmp_path / "web"
    dst = tmp_path / "public"
    src.mkdir()
    for name in ("index.html", "app.js", "styles.css", "config.js", ".nojekyll"):
        (src / name).write_text(name, encoding="utf-8")
    dst.mkdir()
    (dst / "stale.html").write_text("old", encoding="utf-8")

    assert build_static_dir(src, dst) == dst
    assert {p.name for p in dst.iterdir()} == {
        "index.html",
        "app.js",
        "styles.css",
        "config.js",
        ".nojekyll",
    }


def test_skip_db_bootstrap_is_off_by_default_and_env_configurable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert Settings(environment="test", openai_api_key="sk-test").skip_db_bootstrap is False
    monkeypatch.setenv("SKIP_DB_BOOTSTRAP", "true")
    assert Settings(environment="test", openai_api_key="sk-test").skip_db_bootstrap is True


def test_web_client_defaults_to_same_origin() -> None:
    config = (ROOT / "web" / "config.js").read_text(encoding="utf-8")
    assert "apiBase: window.location.origin" in config


def test_serve_web_ui_exposes_the_client_without_shadowing_the_api() -> None:
    from fastapi.testclient import TestClient

    from app.main import create_app

    app = create_app(Settings(environment="test", openai_api_key="sk-test", serve_web_ui=True))
    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200
        assert "<!DOCTYPE html>" in home.text
        assert client.get("/app.js").status_code == 200
        assert client.get("/config.js").status_code == 200
        assert client.get("/api/v1/health/live").json()["status"] == "ok"
