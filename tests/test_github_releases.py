"""Tests for the GitHub client behind `devrel release pr`. No real network."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from devrel_origin.tools.github_releases import (
    BranchExistsError,
    GitHubReleaseError,
    GitHubReleases,
    NotFoundError,
    PullRequestRefusedError,
    Release,
    ReleaseCommit,
    pick_previous,
    pull_numbers,
)
from devrel_origin.tools.github_tools import GITHUB_API

API = f"{GITHUB_API}/repos/acme/tool"


def _rel(tag: str, day: int, prerelease: bool = False) -> Release:
    return Release(tag, tag, "", "", f"2026-01-{day:02d}T00:00:00Z", prerelease)


@pytest.fixture
async def gh():
    client = GitHubReleases("acme/tool", "t0ken")
    yield client
    await client.close()


# --- Pure helpers -----------------------------------------------------------


@pytest.mark.parametrize(
    ("current", "others", "expected"),
    [
        (_rel("v1.10.0", 9), [_rel("v1.9.0", 5), _rel("v1.2.0", 1)], "v1.9.0"),
        # A patch for an old line is compared with that line, not with 2.0.0.
        (_rel("v1.9.5", 9), [_rel("v2.0.0", 8), _rel("v1.9.4", 5)], "v1.9.4"),
        # Pre-releases do not count for a full release, but do for each other.
        (_rel("v2.0.0", 9), [_rel("v2.0.0-rc.1", 8, True), _rel("v1.0.0", 1)], "v1.0.0"),
        (
            _rel("v2.0.0-rc.10", 9, True),
            [_rel("v2.0.0-rc.9", 8, True), _rel("v1.0.0", 1)],
            "v2.0.0-rc.9",
        ),
        # Packages of a monorepo never mix.
        (_rel("ui@1.1.0", 9), [_rel("core@1.0.9", 8), _rel("ui@1.0.0", 2)], "ui@1.0.0"),
        (_rel("ui@1.0.0", 9), [_rel("core@0.9.0", 8)], None),
        # Tags without a version fall back to dates.
        (_rel("winter", 9), [_rel("autumn", 5), _rel("later", 10)], "autumn"),
        (_rel("v1.0.0", 9), [], None),
    ],
)
def test_pick_previous(current, others, expected):
    found = pick_previous(current, [current, *others])
    assert (found.tag if found else None) == expected


def test_pull_numbers_reads_squash_and_merge_titles_only():
    commits = [
        ReleaseCommit("a", "feat: bulk API (#12)\n\nFixes (#99)"),
        ReleaseCommit("b", "Merge pull request #13 from x/y"),
        ReleaseCommit("c", "docs: see issue #7"),
        ReleaseCommit("d", "fix: again (#12)"),
    ]
    assert pull_numbers(commits) == [12, 13]


def test_repo_name_is_checked():
    with pytest.raises(GitHubReleaseError, match="OWNER/REPO"):
        GitHubReleases("acme/tool/../../user")


# --- Requests ---------------------------------------------------------------


@respx.mock
async def test_tag_is_encoded_in_the_path(gh):
    route = respx.get(url__startswith=f"{API}/releases/tags/").mock(
        return_value=httpx.Response(200, json={"tag_name": "pkg/v1", "published_at": None})
    )
    release = await gh.get_release("pkg/v1")
    assert release.tag == "pkg/v1"
    assert route.calls.last.request.url.raw_path.endswith(b"/releases/tags/pkg%2Fv1")
    assert route.calls.last.request.headers["authorization"] == "Bearer t0ken"


@respx.mock
async def test_no_release_yet_is_not_an_error(gh):
    respx.get(f"{API}/releases/latest").mock(return_value=httpx.Response(404, json={}))
    repository = respx.get(API)
    repository.mock(return_value=httpx.Response(200, json={"default_branch": "main"}))
    assert await gh.latest_release() is None
    # The same answer for a repository nobody can see is an error.
    repository.mock(return_value=httpx.Response(404, json={}))
    with pytest.raises(NotFoundError, match="the token cannot see it"):
        await gh.latest_release()


@respx.mock
async def test_releases_are_read_past_the_first_page(gh):
    def page(request):
        number = int(request.url.params["page"])
        count = 100 if number == 1 else 1
        return httpx.Response(200, json=[{"tag_name": f"v{number}.{i}"} for i in range(count)])

    respx.get(f"{API}/releases").mock(side_effect=page)
    releases = await gh.list_releases()
    assert (len(releases), releases[-1].tag) == (101, "v2.0")


@respx.mock
async def test_pull_request_limit_keeps_the_newest(gh, monkeypatch):
    monkeypatch.setattr("devrel_origin.tools.github_releases.PR_FETCH_LIMIT", 2)
    respx.get(url__startswith=f"{API}/pulls/").mock(
        return_value=httpx.Response(200, json={"title": "t"})
    )
    assert [p.number for p in await gh.merged_pulls([1, 2, 3])] == [2, 3]


@respx.mock
async def test_find_pull_prefers_open_and_ignores_other_branches(gh):
    def pull(number, state, ref="marketing/v1", merged=None):
        return {
            "number": number,
            "html_url": f"u{number}",
            "state": state,
            "merged_at": merged,
            "head": {"ref": ref},
        }

    route = respx.get(f"{API}/pulls").mock(
        return_value=httpx.Response(
            200,
            json=[pull(9, "open", ref="other"), pull(3, "closed", merged="x"), pull(2, "open")],
        )
    )
    found = await gh.find_pull("marketing/v1")
    assert (found.number, found.state) == (2, "open")
    assert dict(route.calls.last.request.url.params) == {
        "head": "acme:marketing/v1",
        "state": "all",
        "per_page": "30",
    }


@respx.mock
async def test_create_branch_makes_the_ref_last(gh):
    respx.get(f"{API}/git/ref/heads/main").mock(
        return_value=httpx.Response(200, json={"object": {"sha": "base"}})
    )
    respx.get(f"{API}/git/commits/base").mock(
        return_value=httpx.Response(200, json={"tree": {"sha": "basetree"}})
    )
    tree = respx.post(f"{API}/git/trees").mock(
        return_value=httpx.Response(201, json={"sha": "newtree"})
    )
    commit = respx.post(f"{API}/git/commits").mock(
        return_value=httpx.Response(201, json={"sha": "newcommit"})
    )
    ref = respx.post(f"{API}/git/refs").mock(return_value=httpx.Response(201, json={}))

    await gh.create_branch(
        branch="marketing/v1", base="main", files={"marketing/a.md": "hi"}, message="m"
    )

    sent = json.loads(tree.calls.last.request.content)
    assert sent["base_tree"] == "basetree"
    assert sent["tree"] == [
        {"path": "marketing/a.md", "mode": "100644", "type": "blob", "content": "hi"}
    ]
    assert json.loads(commit.calls.last.request.content)["parents"] == ["base"]
    assert json.loads(ref.calls.last.request.content) == {
        "ref": "refs/heads/marketing/v1",
        "sha": "newcommit",
    }
    assert respx.calls.last.request.url.path.endswith("/git/refs")


@respx.mock
async def test_create_branch_never_moves_an_existing_one(gh):
    respx.get(f"{API}/git/ref/heads/main").mock(
        return_value=httpx.Response(200, json={"object": {"sha": "base"}})
    )
    respx.get(f"{API}/git/commits/base").mock(
        return_value=httpx.Response(200, json={"tree": {"sha": "t"}})
    )
    respx.post(f"{API}/git/trees").mock(return_value=httpx.Response(201, json={"sha": "t2"}))
    respx.post(f"{API}/git/commits").mock(return_value=httpx.Response(201, json={"sha": "c"}))
    respx.post(f"{API}/git/refs").mock(
        return_value=httpx.Response(422, json={"message": "Reference already exists"})
    )
    with pytest.raises(BranchExistsError):
        await gh.create_branch(branch="marketing/v1", base="main", files={"a": "b"}, message="m")
    assert not [c for c in respx.calls if c.request.method in {"PATCH", "PUT", "DELETE"}]


# --- Messages for the person running it -------------------------------------


@respx.mock
async def test_read_only_token_names_the_two_permissions(gh):
    respx.post(f"{API}/git/blobs").mock(
        return_value=httpx.Response(
            403, json={"message": "Resource not accessible by personal access token"}
        )
    )
    with pytest.raises(GitHubReleaseError) as err:
        await gh.check_can_write()
    assert "Contents: read and write" in str(err.value)
    assert "Pull requests: read and write" in str(err.value)


@respx.mock
async def test_actions_setting_is_named_when_github_refuses_the_pr(gh):
    respx.post(f"{API}/pulls").mock(
        return_value=httpx.Response(
            403,
            json={"message": "GitHub Actions is not permitted to create or approve pull requests."},
        )
    )
    with pytest.raises(PullRequestRefusedError) as err:
        await gh.open_pull(branch="marketing/v1", base="main", title="t", body="b")
    assert "Allow GitHub Actions to create and approve pull requests" in str(err.value)
    assert "does not call the model" in str(err.value)


@respx.mock
@pytest.mark.parametrize(
    ("response", "words"),
    [
        (httpx.Response(401, json={"message": "Bad credentials"}), "rejected the token"),
        (
            httpx.Response(403, headers={"x-ratelimit-remaining": "0"}, json={"message": "limit"}),
            "rate limit",
        ),
        (httpx.Response(502, text="<html>"), "HTTP 502"),
    ],
)
async def test_read_failures_are_explained(gh, response, words):
    respx.get(f"{API}/releases").mock(return_value=response)
    with pytest.raises(GitHubReleaseError, match=words) as err:
        await gh.list_releases()
    assert "t0ken" not in str(err.value)


@respx.mock
async def test_missing_release_and_lost_connection(gh):
    respx.get(f"{API}/releases/tags/v9").mock(return_value=httpx.Response(404, json={}))
    with pytest.raises(NotFoundError, match="published release v9"):
        await gh.get_release("v9")
    respx.get(f"{API}/releases").mock(side_effect=httpx.ConnectTimeout("x"))
    with pytest.raises(GitHubReleaseError, match="Could not reach GitHub"):
        await gh.list_releases()
