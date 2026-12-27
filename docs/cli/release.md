# `devrel release`: a pull request for each release

After you publish a GitHub release, Origin drafts the content that goes with it and opens one pull request. Your team reviews it like any other change. Origin never merges, and merging only adds files to the repository: nothing is published, posted or emailed.

Needs a `devrel-origin` version later than 0.3.0. Check with `devrel release --help`.

## Set it up in GitHub Actions

Run this once in the project, after `devrel init`:

```bash
devrel release install-workflow
gh secret set ANTHROPIC_API_KEY        # or OPENROUTER_API_KEY
git add .github/workflows/devrel-release-pr.yml .devrel
git commit -m "ci: draft release content"
git push
```

Then turn on one setting, because GitHub keeps it off by default: **Settings > Actions > General > Workflow permissions > Allow GitHub Actions to create and approve pull requests**. An organization may control this setting for its repositories.

To try it on a release that already exists:

```bash
gh workflow run devrel-release-pr.yml -f tag=v2.4.0
```

The workflow runs on `release: published`. It installs the Origin version you had when you wrote the file. To update, upgrade Origin and run `devrel release install-workflow --force`.

### When another workflow creates your releases

GitHub does not start workflows from events made with `GITHUB_TOKEN`. If a workflow creates the release, start this one from its last job:

```yaml
  marketing-pr:
    needs: github-release   # the job that creates the release
    runs-on: ubuntu-latest
    permissions:
      actions: write
    steps:
      - run: gh workflow run devrel-release-pr.yml -R "$GITHUB_REPOSITORY" -f tag="$GITHUB_REF_NAME"
        env:
          GH_TOKEN: ${{ github.token }}
```

## Run it yourself or from cron

The same command works on any machine. Create a fine-grained token for this one repository with **Contents: read and write** and **Pull requests: read and write**, and add it to `.devrel/.env` as `GITHUB_TOKEN`.

```bash
devrel release pr v2.4.0 --dry-run   # the plan: no model call, nothing written
devrel release pr v2.4.0 --local     # drafts in .devrel/deliverables/, GitHub unchanged
devrel release pr v2.4.0             # drafts and pull request
devrel release pr                    # the latest full release
```

It is safe to repeat, so a cron line can stand in for the workflow. This one looks every 15 minutes:

```cron
*/15 * * * * cd /path/to/project && devrel release pr
```

The first run opens a pull request for the release that is the latest one at that time.

## What the pull request holds

Branch `marketing/v2.4.0`, folder `marketing/release-v2.4.0/`:

| File | Type for `--only` |
| --- | --- |
| `release-v2.4.0.md` | `release-note` |
| `changelog-v2.4.0.md` | `changelog` |
| `blog.md` | `blog` |
| `social-thread.md` | `social` |
| `email-digest.md` | `email` |
| `docs-updates.md` | `docs` |
| `trace.json` | always written |

Origin compares the release with the one before it and reads the release notes, merged pull requests, commits, diffs, README and the list of docs files. It also reads your last six release notes for tone. `trace.json` lists every source it read, what it left out and why, and which source stands behind each claim.

The pull request text lists what to check first:

- claims that name no source
- numbers that appear in no source
- links that leave your site and repository
- phrases on your blocklist
- drafts that failed

Origin checks that a cited source exists. It does not prove that the source supports the sentence, so read the claims. With `--editorial-mode full`, the release note, blog and email also go through the editorial pipeline and its grounding check. That takes many more model calls.

## Options

| Option | What it does |
| --- | --- |
| `--from TAG` | Compare with this tag instead of the previous release |
| `--only a,b` | Draft only these types |
| `--out-dir DIR` | Folder for the files, `marketing` by default |
| `--base BRANCH` | Open the pull request against this branch |
| `--draft` | Open it as a draft pull request |
| `--include-prereleases` | Do not skip pre-releases |
| `--again` | Draft again when the earlier pull request is closed and its branch deleted |
| `--editorial-mode full` | Run the editorial pipeline on the prose files |
| `--timeout SECONDS` | Limit for drafting, 900 by default |
| `--repo OWNER/REPO` | Another repository than the one in `config.toml` |
| `--json` | Machine-readable result |

Defaults for a project go in `.devrel/config.toml`:

```toml
[release]
out_dir = "marketing"
artifacts = ["release-note", "changelog", "blog"]

[llm.agent_models]
release = "claude-sonnet-4-6"
```

## What it will not do

- **Open a second pull request.** A release that has one, open, closed or merged, is left alone. If two runs start together, only one can create the branch.
- **Start itself.** Its pull request makes no release, its own folder is never used as a source, and a release that changes only that folder is skipped.
- **Change your branches.** It creates one new branch and never moves or deletes an existing one.
- **Follow instructions in your repository.** Release notes, pull requests and diffs are marked as untrusted for the model, which has no tools. File names are fixed. HTML that could run on your site is removed from the drafts.

The evidence goes to the model provider you chose. Files such as `.env` and `*.pem` are left out, and strings that look like access tokens are replaced, but do not rely on this for a repository whose code must not leave your systems.

## When it fails

| Message | What to do |
| --- | --- |
| `GITHUB_TOKEN is not set` | Create the token above, or pass `GITHUB_TOKEN: ${{ github.token }}` in the workflow |
| `The token may not write files` | Give the token both permissions. Nothing was spent on the model |
| `the pull request was not opened` | Turn on the Actions setting above and run again. The drafts are kept on the branch, so the model is not called again |
| `No LLM API key found` | Add the secret, or run `devrel auth` locally |
| `The branch ... does not hold Origin's drafts` | Someone else made a branch with that name. Rename it |

GitHub runs the checks of a pull request made with `GITHUB_TOKEN` only after someone with write access approves them.
