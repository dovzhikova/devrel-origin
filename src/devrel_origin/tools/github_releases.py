"""GitHub release client: read one release, open one pull request for it.

Used by `devrel release pr`. Everything goes through the REST API, so the
command never touches the user's working tree or local branches.

What a token needs, and nothing more:
- Contents: read and write (read the compare range, create one new branch)
- Pull requests: read and write (look for an earlier PR, open one)

There is deliberately no method that merges, approves, updates an existing
branch, or pushes to the base branch.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from devrel_origin.tools.github_tools import API_TIMEOUT, GITHUB_API

logger = logging.getLogger(__name__)

PR_FETCH_LIMIT = 30
_RAW = {"Accept": "application/vnd.github.raw+json"}


class GitHubReleaseError(Exception):
    """A GitHub step failed. The message is written for the person running
    the command: what failed and what to change."""


class NotFoundError(GitHubReleaseError):
    """The release, tag or repository does not exist, or the token cannot see it."""


class BranchExistsError(GitHubReleaseError):
    """The branch for this release is already there."""


class PullRequestRefusedError(GitHubReleaseError):
    """The branch was created, but GitHub refused to open the pull request."""


@dataclass(frozen=True)
class Release:
    tag: str
    name: str
    body: str
    url: str
    published_at: str
    prerelease: bool = False


@dataclass(frozen=True)
class ChangedFile:
    path: str
    status: str
    additions: int
    deletions: int
    patch: str = ""


@dataclass(frozen=True)
class ReleaseCommit:
    sha: str
    message: str
    url: str = ""


@dataclass(frozen=True)
class MergedPull:
    number: int
    title: str
    body: str
    url: str
    head_ref: str = ""


@dataclass(frozen=True)
class Comparison:
    commits: list[ReleaseCommit] = field(default_factory=list)
    files: list[ChangedFile] = field(default_factory=list)
    total_commits: int = 0


@dataclass(frozen=True)
class PullRequest:
    number: int
    url: str
    state: str  # "open", "closed" or "merged"


_SEMVER_RE = re.compile(r"^(?P<prefix>.*?)[vV]?(?P<nums>\d+(?:\.\d+){1,2})(?P<rest>[-+.].*)?$")
_PULL_REF_RE = re.compile(r"\(#(\d+)\)|^Merge pull request #(\d+)", re.MULTILINE)


def _version_key(tag: str) -> tuple[str, tuple[Any, ...]] | None:
    """Split a tag into (prefix, sortable version). `pkg@1.2.0` and `v1.2.0`
    get different prefixes, so packages of a monorepo never mix."""
    m = _SEMVER_RE.match(tag)
    if not m:
        return None
    nums = tuple(int(n) for n in m.group("nums").split("."))
    nums += (0,) * (3 - len(nums))
    rest = (m.group("rest") or "").split("+", 1)[0]
    pieces = tuple(
        (0, int(p), "") if p.isdigit() else (1, 0, p) for p in re.split(r"[-.]", rest) if p
    )
    # A final release sorts after its own pre-releases.
    return m.group("prefix"), (nums, not pieces, pieces)


def pick_previous(current: Release, releases: list[Release]) -> Release | None:
    """The release that `current` should be compared with.

    For version tags this is the highest lower version with the same prefix,
    so a 1.9.5 patch published after 2.0.0 is still compared with 1.9.4. For
    any other tag it is the release published just before.
    """
    pool = [
        r for r in releases if r.tag != current.tag and (current.prerelease or not r.prerelease)
    ]
    key = _version_key(current.tag)
    if key is None:
        older = [r for r in pool if r.published_at < current.published_at]
        return max(older, key=lambda r: r.published_at, default=None)
    prefix, version = key
    lower = [
        (other[1], r)
        for r in pool
        if (other := _version_key(r.tag)) and other[0] == prefix and other[1] < version
    ]
    return max(lower, key=lambda pair: pair[0])[1] if lower else None


def pull_numbers(commits: list[ReleaseCommit]) -> list[int]:
    """Pull request numbers named by squash and merge commits, in order."""
    found: dict[int, None] = {}
    for commit in commits:
        title = commit.message.split("\n", 1)[0]
        for m in _PULL_REF_RE.finditer(title):
            found[int(m.group(1) or m.group(2))] = None
    return list(found)


class GitHubReleases:
    """Async client for the calls that `devrel release pr` makes."""

    def __init__(self, repo: str, token: str = ""):
        if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo):
            raise GitHubReleaseError(f"{repo!r} is not a repository name. Use OWNER/REPO.")
        self.repo = repo
        self.owner = repo.split("/", 1)[0]
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.AsyncClient(
            base_url=GITHUB_API,
            headers=headers,
            timeout=API_TIMEOUT,
            follow_redirects=True,
        )

    async def close(self) -> None:
        await self._client.aclose()

    # -- Plumbing ---------------------------------------------------------

    async def _send(self, method: str, path: str, doing: str, **kwargs: Any) -> httpx.Response:
        try:
            resp = await self._client.request(method, f"/repos/{self.repo}{path}", **kwargs)
        except httpx.HTTPError as exc:
            raise GitHubReleaseError(
                f"Could not reach GitHub to {doing} ({type(exc).__name__}). Run the command again."
            ) from exc
        if resp.is_success:
            return resp
        raise self._error(resp, doing, writing=method != "GET")

    def _error(self, resp: httpx.Response, doing: str, *, writing: bool) -> GitHubReleaseError:
        try:
            detail = str(resp.json().get("message", ""))[:200]
        except (ValueError, AttributeError):
            detail = ""
        said = f' GitHub said: "{detail}".' if detail else ""
        code = resp.status_code
        limited = code == 429 or resp.headers.get("x-ratelimit-remaining") == "0"
        if limited or (code == 403 and "rate limit" in detail.lower()):
            return GitHubReleaseError(f"GitHub's rate limit stopped the attempt to {doing}.{said}")
        if code == 401:
            return GitHubReleaseError(
                f"GitHub rejected the token, so I could not {doing}. "
                "Check that GITHUB_TOKEN is current."
            )
        if writing and code in (403, 404):
            return GitHubReleaseError(
                f"The token may not {doing} in {self.repo}.{said} It needs Contents: read and "
                "write, and Pull requests: read and write. In a GitHub Actions workflow, set "
                "`permissions: {contents: write, pull-requests: write}`."
            )
        if code == 404:
            return NotFoundError(
                f"Could not {doing}: not found in {self.repo}, or the token cannot see it."
            )
        return GitHubReleaseError(f"Could not {doing}: HTTP {code}.{said}")

    # -- Reading ----------------------------------------------------------

    async def default_branch(self) -> str:
        resp = await self._send("GET", "", "read the repository")
        return str(resp.json()["default_branch"])

    @staticmethod
    def _release(item: dict[str, Any]) -> Release:
        return Release(
            tag=item["tag_name"],
            name=item.get("name") or item["tag_name"],
            body=item.get("body") or "",
            url=item.get("html_url", ""),
            published_at=item.get("published_at") or "",
            prerelease=bool(item.get("prerelease")),
        )

    async def get_release(self, tag: str) -> Release:
        resp = await self._send(
            "GET", f"/releases/tags/{quote(tag, safe='')}", f"read the published release {tag}"
        )
        return self._release(resp.json())

    async def latest_release(self) -> Release | None:
        """The latest full release, or None when nothing is published yet."""
        try:
            resp = await self._send("GET", "/releases/latest", "read the latest release")
        except NotFoundError:
            # Also the answer for a repository that is mistyped or out of reach,
            # and then this raises.
            await self.default_branch()
            return None
        return self._release(resp.json())

    async def list_releases(self) -> list[Release]:
        """Newest first, up to 1000, which is where GitHub stops too."""
        found: list[Release] = []
        for page in range(1, 11):
            resp = await self._send(
                "GET", "/releases", "list releases", params={"per_page": 100, "page": page}
            )
            items = resp.json()
            found += [self._release(i) for i in items if not i.get("draft")]
            if len(items) < 100:
                break
        return found

    async def commit_sha(self, ref: str) -> str:
        resp = await self._send("GET", f"/commits/{quote(ref, safe='')}", f"find the tag {ref}")
        return str(resp.json()["sha"])

    async def compare(self, base: str, head: str) -> Comparison:
        """Commits and files between two refs. GitHub returns at most 250
        commits and 300 files here; `total_commits` says when that cut in."""
        resp = await self._send(
            "GET",
            f"/compare/{quote(base, safe='')}...{quote(head, safe='')}",
            f"compare {base} with {head}",
        )
        data = resp.json()
        return Comparison(
            commits=[self._commit(c) for c in data.get("commits", [])],
            files=[
                ChangedFile(
                    path=f["filename"],
                    status=f.get("status", ""),
                    additions=int(f.get("additions", 0)),
                    deletions=int(f.get("deletions", 0)),
                    patch=f.get("patch") or "",
                )
                for f in data.get("files", [])
            ],
            total_commits=int(data.get("total_commits", 0)),
        )

    @staticmethod
    def _commit(item: dict[str, Any]) -> ReleaseCommit:
        return ReleaseCommit(
            sha=item["sha"],
            message=(item.get("commit") or {}).get("message", ""),
            url=item.get("html_url", ""),
        )

    async def commits_up_to(self, sha: str, limit: int = 100) -> list[ReleaseCommit]:
        """For a first release there is nothing to compare with."""
        resp = await self._send(
            "GET", "/commits", "list commits", params={"sha": sha, "per_page": limit}
        )
        return [self._commit(c) for c in resp.json()]

    async def merged_pulls(self, numbers: list[int]) -> list[MergedPull]:
        """Commits arrive oldest first, so the newest pull requests are last."""
        gate = asyncio.Semaphore(5)

        async def fetch(number: int) -> MergedPull | None:
            async with gate:
                try:
                    resp = await self._send("GET", f"/pulls/{number}", f"read PR #{number}")
                except NotFoundError:
                    return None  # the number belonged to an issue
            data = resp.json()
            return MergedPull(
                number=number,
                title=data.get("title") or "",
                body=data.get("body") or "",
                url=data.get("html_url", ""),
                head_ref=(data.get("head") or {}).get("ref", ""),
            )

        results = await asyncio.gather(*(fetch(n) for n in numbers[-PR_FETCH_LIMIT:]))
        return [r for r in results if r is not None]

    async def readme(self, sha: str) -> str:
        try:
            resp = await self._send(
                "GET", "/readme", "read the README", params={"ref": sha}, headers=_RAW
            )
        except NotFoundError:
            return ""
        return resp.text

    async def markdown_paths(self, sha: str) -> list[str]:
        resp = await self._send(
            "GET", f"/git/trees/{sha}", "list the docs files", params={"recursive": "1"}
        )
        return [
            t["path"]
            for t in resp.json().get("tree", [])
            if t.get("type") == "blob" and t["path"].lower().endswith((".md", ".mdx", ".rst"))
        ]

    async def find_pull(self, branch: str) -> PullRequest | None:
        """The PR already opened from `branch`, whatever its state. An open one
        wins over closed ones."""
        resp = await self._send(
            "GET",
            "/pulls",
            "look for an earlier pull request",
            params={"head": f"{self.owner}:{branch}", "state": "all", "per_page": 30},
        )
        pulls = [
            PullRequest(
                number=p["number"],
                url=p["html_url"],
                state="merged" if p.get("merged_at") else p["state"],
            )
            for p in resp.json()
            # GitHub ignores a head filter it cannot parse, so check it here too.
            if (p.get("head") or {}).get("ref") == branch
        ]
        return next((p for p in pulls if p.state == "open"), pulls[0] if pulls else None)

    async def branch_sha(self, branch: str) -> str | None:
        try:
            resp = await self._send(
                "GET", f"/git/ref/heads/{quote(branch)}", f"look for the branch {branch}"
            )
        except NotFoundError:
            return None
        return str(resp.json()["object"]["sha"])

    async def read_file(self, path: str, ref: str) -> str | None:
        try:
            resp = await self._send(
                "GET",
                f"/contents/{quote(path)}",
                f"read {path}",
                params={"ref": ref},
                headers=_RAW,
            )
        except NotFoundError:
            return None
        return resp.text

    # -- Writing ----------------------------------------------------------

    async def check_can_write(self) -> None:
        """Fail on a read-only token before any model call is paid for.

        Stores one unreferenced blob, which appears in no branch, commit or
        file listing.
        """
        await self._send(
            "POST",
            "/git/blobs",
            "write files",
            json={"content": "devrel-origin write check", "encoding": "utf-8"},
        )

    async def create_branch(
        self, *, branch: str, base: str, files: dict[str, str], message: str
    ) -> str:
        """Create `branch` from `base` with one commit that adds `files`.

        The branch ref is created last, so it either holds the whole commit or
        does not exist. An existing branch is never moved.
        """
        base_sha = await self.branch_sha(base)
        if base_sha is None:
            raise NotFoundError(f"The base branch {base} does not exist in {self.repo}.")
        commit = await self._send("GET", f"/git/commits/{base_sha}", f"read the head of {base}")
        tree = await self._send(
            "POST",
            "/git/trees",
            "write files",
            json={
                "base_tree": commit.json()["tree"]["sha"],
                "tree": [
                    {"path": path, "mode": "100644", "type": "blob", "content": content}
                    for path, content in files.items()
                ],
            },
        )
        new = await self._send(
            "POST",
            "/git/commits",
            "create a commit",
            json={"message": message, "tree": tree.json()["sha"], "parents": [base_sha]},
        )
        sha = str(new.json()["sha"])
        try:
            await self._send(
                "POST",
                "/git/refs",
                f"create the branch {branch}",
                json={"ref": f"refs/heads/{branch}", "sha": sha},
            )
        except GitHubReleaseError as exc:
            if "already exists" in str(exc):
                raise BranchExistsError(f"The branch {branch} already exists.") from exc
            raise
        return sha

    async def open_pull(
        self, *, branch: str, base: str, title: str, body: str, draft: bool = False
    ) -> PullRequest:
        try:
            resp = await self._send(
                "POST",
                "/pulls",
                "open a pull request",
                json={"title": title, "head": branch, "base": base, "body": body, "draft": draft},
            )
        except GitHubReleaseError as exc:
            hint = ""
            if "not permitted to create or approve" in str(exc):
                hint = (
                    " Turn on Settings > Actions > General > Workflow permissions > "
                    '"Allow GitHub Actions to create and approve pull requests".'
                )
            raise PullRequestRefusedError(
                f"The drafts are on the branch {branch}, but the pull request was not opened. "
                f"{exc}{hint} Then run the command again: it opens the pull request from that "
                "branch and does not call the model."
            ) from exc
        data = resp.json()
        return PullRequest(number=data["number"], url=data["html_url"], state="open")
