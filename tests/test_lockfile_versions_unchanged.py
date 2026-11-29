import subprocess
import tomllib

import pytest

from tests import support_runner as support

TAG = "frozen-extension-v1"


def git_show(path: str) -> bytes:
    shown = subprocess.run(
        ["git", "show", f"{TAG}:{path}"], cwd=support.REPO_ROOT, capture_output=True, check=False
    )
    if shown.returncode != 0:
        pytest.skip(f"tag not present: {TAG}")
    return shown.stdout


def locked_versions(content: bytes) -> dict[str, str]:
    packages = tomllib.loads(content.decode("utf-8"))["package"]
    return {package["name"]: package.get("version", "") for package in packages}


def current(path: str) -> bytes:
    return (support.REPO_ROOT / path).read_bytes()


def test_no_version_already_in_the_lock_changes():
    tagged = locked_versions(git_show("uv.lock"))
    now = locked_versions(current("uv.lock"))
    assert sorted(set(tagged) - set(now)) == []
    assert {
        name: (version, now[name]) for name, version in tagged.items() if now[name] != version
    } == {}


def test_the_lock_only_adds_python_docx():
    tagged = locked_versions(git_show("uv.lock"))
    now = locked_versions(current("uv.lock"))
    assert sorted(set(now) - set(tagged)) == ["python-docx"]


def test_project_dependencies_only_add_python_docx():
    tagged = tomllib.loads(git_show("pyproject.toml").decode("utf-8"))["project"]["dependencies"]
    now = tomllib.loads(current("pyproject.toml").decode("utf-8"))["project"]["dependencies"]
    assert now[: len(tagged)] == tagged
    assert [name.split(">")[0] for name in now[len(tagged) :]] == ["python-docx"]
