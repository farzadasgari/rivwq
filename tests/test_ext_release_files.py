import ast
from pathlib import Path

import pytest

from rivwq.validation import ext_check as ech
from tests import support_extension as sx

CONFIG = sx.config()
REPO = sx.REPO_ROOT
FILES = list(CONFIG["release"]["files"])


def module_name(path: Path) -> str:
    return ".".join(path.relative_to(REPO / "src").with_suffix("").parts)


def imports_of(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
        elif isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
    return found


def reachable_files() -> set[str]:
    graph = {module_name(path): imports_of(path) for path in sorted((REPO / "src").rglob("*.py"))}
    todo = [name for name in imports_of(REPO / "pipeline" / "extension.py") if name in graph]
    seen: set[str] = set()
    while todo:
        name = todo.pop()
        if name in seen or name not in graph:
            continue
        seen.add(name)
        todo += list(graph[name])
    return {
        "src/" + name.replace(".", "/") + ".py" for name in seen if not name.endswith("__init__")
    }


def test_every_release_file_exists():
    assert [name for name in FILES if not (REPO / name).is_file()] == []
    assert len(FILES) == len(set(FILES))


def test_every_module_the_entry_point_reaches_is_listed():
    assert sorted(reachable_files() - set(FILES)) == []
    assert "pipeline/extension.py" in FILES


def test_every_config_the_extension_reads_by_pointer_is_listed():
    pointed = {pointer["file"] for pointer in CONFIG["pointers"].values()}
    assert sorted(pointed - set(FILES)) == []
    assert CONFIG["inputs"]["gauges"] in FILES


def test_the_check_reports_the_release_files_present(tmp_path):
    repo = sx.plain_repo(tmp_path / "repo")
    assert ech.release_files_check(repo, CONFIG) == {"present": len(FILES)}


def test_a_missing_release_file_is_refused(tmp_path):
    repo = sx.plain_repo(tmp_path / "repo")
    (repo / "src/rivwq/validation/ext_e4.py").unlink()
    with pytest.raises(ech.ReleaseFilesError, match="missing .*ext_e4.py"):
        ech.release_files_check(repo, CONFIG)


def test_an_untracked_release_file_is_refused(tmp_path):
    repo = sx.plain_repo(tmp_path / "repo")
    sx.git(repo, "rm", "--cached", "--quiet", "pipeline/extension.py")
    with pytest.raises(ech.ReleaseFilesError, match="not tracked by git .*extension.py"):
        ech.release_files_check(repo, CONFIG)


def test_the_check_only_refuses_before_hashing_when_a_release_file_is_missing(tmp_path_factory):
    own = sx.copied(sx.shared(tmp_path_factory), tmp_path_factory.mktemp("release") / "copy")
    sx.git(own.repo, "rm", "--quiet", "config/extension.yaml")
    with pytest.raises(ech.ReleaseFilesError):
        ech.check_only(own.context())
