"""`devrel release {pr, install-workflow}` — a pull request with drafted
content for each GitHub release."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
from importlib.resources import files
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape

from devrel_origin import __version__
from devrel_origin.cli._common import (
    _build_llm_client,
    _load_project_env,
    _read_project_toml,
    _resolve_github_repo,
    find_paths_or_exit,
)
from devrel_origin.core.release_pr import (
    ARTIFACTS,
    ReleasePRError,
    ReleasePROptions,
    ReleasePRResult,
    result_to_dict,
    run_release_pr,
)
from devrel_origin.project.cost_sink import make_sqlite_sink
from devrel_origin.project.paths import ProjectPaths
from devrel_origin.project.state import init_db
from devrel_origin.tools.github_releases import GitHubReleaseError, GitHubReleases

console = Console()

WORKFLOW_PATH = Path(".github") / "workflows" / "devrel-release-pr.yml"

release_app = typer.Typer(
    name="release",
    help="Draft content for a GitHub release and open a pull request with it.",
    no_args_is_help=True,
    add_completion=False,
)


def _repo(paths: ProjectPaths, flag: str) -> str:
    """--repo, then the repository the workflow runs in (its token works only
    there), then GITHUB_REPO and .devrel/config.toml."""
    in_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    running_in = os.environ.get("GITHUB_REPOSITORY", "").strip() if in_actions else ""
    return flag.strip() or running_in or _resolve_github_repo(paths)


def _token() -> str:
    return (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]{escape(message)}[/red]")
    return typer.Exit(code=1)


def _show(result: ReleasePRResult) -> None:
    mark = "[yellow]-[/yellow]" if result.status in {"skipped", "exists"} else "[green]✓[/green]"
    console.print(f"{mark} {escape(result.message)}")
    if result.plan:
        plan = result.plan
        console.print(f"  release      {escape(result.tag)} in {escape(plan['repo'])}")
        console.print(f"  compared to  {escape(plan['previous'] or 'nothing (first release)')}")
        console.print(
            f"  evidence     {plan['pull_requests']} pull requests, {plan['commits']} commits, "
            f"{plan['files']} changed files, {len(plan['left_out'])} left out"
        )
        console.print(
            f"  model        {plan['model_calls']} calls, about "
            f"{plan['prompt_tokens_estimate']} input tokens in all"
        )
        console.print(f"  branch       {escape(result.branch)} -> {escape(plan['base'])}")
        if plan["existing_pull_request"]:
            console.print(f"  already has  {escape(plan['existing_pull_request'])}")
    if result.status in {"opened", "local", "dry_run"}:
        for name in result.files:
            console.print(f"  [dim]{escape(name)}[/dim]", soft_wrap=True)
    if result.pr_url and result.status in {"opened", "exists"}:
        console.print(f"  {escape(result.pr_url)}", soft_wrap=True)


@release_app.command("pr")
def pr_command(
    tag: str | None = typer.Argument(None, help="Release tag. Default: the latest full release."),
    repo: str = typer.Option("", "--repo", help="OWNER/REPO. Default: from .devrel/config.toml."),
    from_tag: str = typer.Option("", "--from", help="Compare with this tag instead."),
    base: str = typer.Option("", "--base", help="Branch to open the pull request against."),
    only: str = typer.Option(
        "", "--only", help=f"Comma-separated content types: {', '.join(ARTIFACTS)}."
    ),
    out_dir: str = typer.Option("", "--out-dir", help="Folder for the files. Default: marketing."),
    editorial_mode: str = typer.Option(
        "fast",
        "--editorial-mode",
        help="fast: one model call per file. full: the editorial pipeline and the grounding "
        "check for the release note, blog and email. Slower and costs more.",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show the plan. No model call, nothing written."
    ),
    local: bool = typer.Option(
        False, "--local", help="Draft into .devrel/deliverables/ and leave GitHub unchanged."
    ),
    include_prereleases: bool = typer.Option(False, "--include-prereleases"),
    draft: bool = typer.Option(False, "--draft", help="Open it as a draft pull request."),
    again: bool = typer.Option(
        False, "--again", help="Draft again when the earlier pull request is closed or merged."
    ),
    timeout_seconds: float = typer.Option(900.0, "--timeout", min=1.0),
    json_output: bool = typer.Option(False, "--json"),
) -> None:
    """Draft content for one release and open one pull request for review.

    Safe to repeat: a release that already has a pull request is left alone.
    Never merges and never publishes.
    """
    paths = find_paths_or_exit(console)
    _load_project_env(paths)
    raw = _read_project_toml(paths)
    project: dict[str, Any] = raw.get("project") or {}
    settings: dict[str, Any] = raw.get("release") or {}

    mode = editorial_mode.strip().lower()
    if mode not in {"fast", "full"}:
        raise _fail("--editorial-mode must be 'fast' or 'full'.")
    if dry_run and local:
        raise _fail("Use --dry-run or --local, not both.")
    target = _repo(paths, repo)
    if not target or target == "OWNER/REPO":
        raise _fail(
            "No GitHub repository is set. Run "
            "`devrel config set project.github_repo OWNER/REPO` or pass --repo."
        )
    token = _token()
    if not token and not (dry_run or local):
        raise _fail(
            "GITHUB_TOKEN is not set. Create a fine-grained token for this one repository with "
            "Contents: read and write, and Pull requests: read and write, then add it to "
            ".devrel/.env. In GitHub Actions, pass GITHUB_TOKEN: ${{ github.token }}. "
            "To try it without a token, use --dry-run."
        )

    configured = settings.get("artifacts")
    if only.strip():
        artifacts = tuple(a.strip() for a in only.split(",") if a.strip())
    elif isinstance(configured, list):
        artifacts = tuple(str(a) for a in configured)
    else:
        artifacts = tuple(ARTIFACTS)
    options = ReleasePROptions(
        tag=tag or None,
        from_tag=from_tag or None,
        base=base or None,
        out_dir=out_dir or str(settings.get("out_dir") or "marketing"),
        artifacts=artifacts,
        editorial_mode=mode,
        include_prereleases=include_prereleases,
        draft=draft,
        dry_run=dry_run,
        local=local,
        again=again,
        timeout_seconds=timeout_seconds,
    )

    llm = None
    if not dry_run:
        llm = _build_llm_client(paths, console)
        # A CI checkout has no state.db, because Git ignores it.
        init_db(paths.state_db)
        llm.set_cost_sink(make_sqlite_sink(paths.state_db))

    async def _do() -> ReleasePRResult:
        github = GitHubReleases(target, token)
        try:
            return await run_release_pr(
                options,
                github=github,
                paths=paths,
                product=str(project.get("name") or target),
                project_url=str(project.get("url") or ""),
                llm_client=llm,
            )
        finally:
            await github.close()
            if llm is not None:
                await llm.aclose()

    try:
        result = asyncio.run(_do())
    except (ReleasePRError, GitHubReleaseError) as exc:
        if json_output:
            typer.echo(json.dumps({"status": "failed", "message": str(exc)}))
            raise typer.Exit(code=1) from None
        raise _fail(str(exc)) from None
    if json_output:
        typer.echo(json.dumps(result_to_dict(result), indent=2))
    else:
        _show(result)


def _git_root(start: Path) -> Path:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=start,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return start
    return Path(out.stdout.strip()).resolve() if out.returncode == 0 else start


def render_workflow(workdir: str = ".", version: str = __version__) -> str:
    """The workflow file, pinned to the installed version."""
    pinned = re.fullmatch(r"\d+(\.\d+)*((a|b|rc)\d+)?", version)
    package = f"devrel-origin=={version}" if pinned else "devrel-origin"
    template = files("devrel_origin.project.templates") / "release-pr.yml"
    return (
        template.read_text(encoding="utf-8")
        .replace("@@PACKAGE@@", package)
        .replace("@@WORKDIR@@", workdir)
    )


@release_app.command("install-workflow")
def install_workflow(
    force: bool = typer.Option(False, "--force", help="Replace a workflow file you have changed."),
    show: bool = typer.Option(False, "--print", help="Print the file and write nothing."),
) -> None:
    """Write the GitHub Actions workflow that runs `devrel release pr` after
    each published release."""
    paths = find_paths_or_exit(console)
    root = _git_root(paths.root)
    workdir = paths.root.relative_to(root).as_posix() if paths.root.is_relative_to(root) else "."
    body = render_workflow(workdir)
    if show:
        typer.echo(body)
        return
    target = root / WORKFLOW_PATH
    if target.is_file() and target.read_text(encoding="utf-8") != body and not force:
        raise _fail(f"{WORKFLOW_PATH} exists and is different. Use --force to replace it.")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body, encoding="utf-8")
    console.print(f"[green]✓[/green] Wrote {WORKFLOW_PATH}")
    console.print(
        "Next:\n"
        f"  1. Commit {WORKFLOW_PATH} and the .devrel/ files that Git tracks.\n"
        "  2. Add the secret ANTHROPIC_API_KEY or OPENROUTER_API_KEY: "
        "Settings > Secrets and variables > Actions.\n"
        '  3. Turn on "Allow GitHub Actions to create and approve pull requests": '
        "Settings > Actions > General > Workflow permissions.\n"
        "  4. Publish a release, or start the workflow by hand for an existing one."
    )
