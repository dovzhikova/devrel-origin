"""Tests for `devrel release pr` and `devrel release install-workflow`."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest
import yaml
from typer.testing import CliRunner

from devrel_origin.cli import app
from devrel_origin.cli.release import WORKFLOW_PATH, render_workflow
from devrel_origin.core.release_pr import ReleasePRError, ReleasePRResult

runner = CliRunner()
RUN = "devrel_origin.cli.release.run_release_pr"
KEYS = (
    "ANTHROPIC_API_KEY",
    "OPENROUTER_API_KEY",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    "GITHUB_REPO",
    "GITHUB_REPOSITORY",
    "GITHUB_ACTIONS",
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    for key in KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    args = ["init", "--non-interactive", "--name", "Tool", "--url", "https://tool.dev"]
    runner.invoke(app, [*args, "--github-repo", "acme/tool"])
    return tmp_path


def _flat(result):
    return " ".join(result.output.split())


def test_missing_github_token_is_explained(project, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    with patch(RUN, AsyncMock()) as run:
        result = runner.invoke(app, ["release", "pr"])
    assert result.exit_code == 1
    assert "GITHUB_TOKEN is not set" in _flat(result)
    assert "Pull requests: read and write" in _flat(result)
    run.assert_not_called()


def test_missing_model_key_is_explained(project, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    with patch(RUN, AsyncMock()) as run:
        result = runner.invoke(app, ["release", "pr"])
    assert result.exit_code == 1
    assert "No LLM API key found" in _flat(result)
    run.assert_not_called()


def test_dry_run_needs_no_keys(project):
    plan = {
        "repo": "acme/tool",
        "base": "main",
        "previous": None,
        "commits": 2,
        "pull_requests": 1,
        "files": 3,
        "left_out": [],
        "model_calls": 6,
        "prompt_tokens_estimate": 1200,
        "existing_pull_request": None,
    }
    done = ReleasePRResult("dry_run", "Dry run.", tag="v1", branch="marketing/v1", plan=plan)
    with patch(RUN, AsyncMock(return_value=done)) as run:
        result = runner.invoke(app, ["release", "pr", "v1", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "about 1200 input tokens" in _flat(result)
    assert run.await_args.args[0].tag == "v1"
    assert run.await_args.kwargs["llm_client"] is None


def test_options_come_from_flags_then_config(project, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    config = project / ".devrel" / "config.toml"
    config.write_text(config.read_text() + '\n[release]\nout_dir = "x"\nartifacts = ["blog"]\n')
    done = ReleasePRResult("opened", "Opened.", pr_url="https://github.com/acme/tool/pull/1")
    with patch(RUN, AsyncMock(return_value=done)) as run:
        first = runner.invoke(app, ["release", "pr"])
        runner.invoke(app, ["release", "pr", "--only", "social, email", "--out-dir", "y"])
    assert "https://github.com/acme/tool/pull/1" in first.output
    a, b = (call.args[0] for call in run.await_args_list)
    assert (a.out_dir, a.artifacts, a.tag) == ("x", ("blog",), None)
    assert (b.out_dir, b.artifacts) == ("y", ("social", "email"))
    assert run.await_args.kwargs["product"] == "Tool"


def test_inside_actions_the_workflow_repository_wins(project, monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_REPOSITORY", "fork/tool")
    done = ReleasePRResult("skipped", "None yet.")
    with patch(RUN, AsyncMock(return_value=done)) as run:
        runner.invoke(app, ["release", "pr", "--dry-run"])
        assert run.await_args.kwargs["github"].repo == "fork/tool"
        runner.invoke(app, ["release", "pr", "--dry-run", "--repo", "other/tool"])
        assert run.await_args.kwargs["github"].repo == "other/tool"


def test_failures_exit_1_and_stay_readable_as_json(project):
    with patch(RUN, AsyncMock(side_effect=ReleasePRError("No [draft] was written."))):
        plain = runner.invoke(app, ["release", "pr", "--dry-run"])
        as_json = runner.invoke(app, ["release", "pr", "--dry-run", "--json"])
    assert plain.exit_code == as_json.exit_code == 1
    assert "No [draft] was written." in plain.output
    assert json.loads(as_json.output) == {"status": "failed", "message": "No [draft] was written."}


# --- The workflow file ------------------------------------------------------


def test_workflow_asks_for_two_permissions_and_cannot_loop():
    text = render_workflow(version="1.2.3")
    data = yaml.safe_load(text)
    # YAML 1.1 reads the key `on` as true.
    triggers = data.get("on", data.get(True))
    assert set(triggers) == {"release", "workflow_dispatch"}
    assert triggers["release"]["types"] == ["published"]
    assert data["permissions"] == {"contents": "write", "pull-requests": "write"}
    steps = data["jobs"]["draft"]["steps"]
    assert steps[0]["with"]["persist-credentials"] is False
    assert "devrel-origin==1.2.3" in steps[2]["run"]
    assert not any("${{" in s.get("run", "") for s in steps)
    # Only the last step sees the keys.
    assert ["env" in s for s in steps] == [False, False, False, True]
    assert "@@" not in text


def test_unreleased_version_is_not_pinned():
    assert 'install "devrel-origin"' in render_workflow(version="0.0.0+unknown")


def test_install_workflow_keeps_a_changed_file(project):
    target = project / WORKFLOW_PATH
    assert runner.invoke(app, ["release", "install-workflow"]).exit_code == 0
    assert target.read_text() == render_workflow()
    assert runner.invoke(app, ["release", "install-workflow"]).exit_code == 0
    target.write_text("mine")
    refused = runner.invoke(app, ["release", "install-workflow"])
    assert refused.exit_code == 1 and target.read_text() == "mine"
    assert runner.invoke(app, ["release", "install-workflow", "--force"]).exit_code == 0
    assert target.read_text() == render_workflow()


def test_install_workflow_finds_the_git_root(project, monkeypatch):
    import subprocess

    outer = project / "mono"
    inner = outer / "packages" / "tool"
    inner.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(outer)], check=True)
    monkeypatch.chdir(inner)
    init = ["init", "--non-interactive", "--name", "T", "--url", "", "--github-repo", "a/b"]
    assert runner.invoke(app, init).exit_code == 0
    assert runner.invoke(app, ["release", "install-workflow"]).exit_code == 0
    text = (outer / WORKFLOW_PATH).read_text()
    assert 'working-directory: "packages/tool"' in text


def test_print_writes_nothing(project):
    result = runner.invoke(app, ["release", "install-workflow", "--print"])
    assert "Release content PR" in result.output
    assert not (project / WORKFLOW_PATH).exists()
