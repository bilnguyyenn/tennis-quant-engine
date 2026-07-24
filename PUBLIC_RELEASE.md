# Public release procedure

Keep the GitHub repository private until every item below is complete.

## 1. Choose the source-code license

The project owner must make this choice because an open-source license grants
legal rights that cannot be inferred from a request to make a repository
public.

- Add `LICENSE` with the chosen code license.
- Keep the third-party data notice in `DATA_SOURCES.md`.
- Do not imply that the code license relicenses Sackmann-derived or scraped
  data.

## 2. Verify the candidate tree

```bash
git status --short
git diff --check
git ls-files --others --exclude-standard
python -m pip install -r requirements-dev.txt
python -m compileall -q .
ruff check . --select E9,F63,F7,F82
python -m pytest -q \
  test_strategy_calibration.py \
  test_engine_correctness.py \
  test_new_modules.py \
  test_security.py
```

Review every file that would be published:

```bash
git add -A
git diff --cached --stat
git diff --cached --name-only
git diff --cached
```

If anything private appears, unstage it with `git restore --staged <path>`,
add an appropriate ignore rule, and rotate any exposed credential.

## 3. Commit the working tree

This repository is already configured locally to use the owner's GitHub
`noreply` email for future commits.

```bash
git commit -m "Prepare repository for public release"
```

## 4. Create a clean one-commit public history

The local and remote `main` branches currently have unrelated histories, and
older local commits contain a personal email address. Build a new root commit
from the verified tree instead of merging those histories:

```bash
release_tree=$(git rev-parse 'HEAD^{tree}')
release_commit=$(printf '%s\n' "Public release" | git commit-tree "$release_tree")
git branch -f codex/public-release "$release_commit"
git show --no-patch --format=fuller codex/public-release
git log codex/public-release --format='%ae'
```

The final command should show only the GitHub `users.noreply.github.com`
address.

Push the review branch while the repository is still private:

```bash
git push -u origin codex/public-release
```

Wait for CI to pass. Then replace `main` only if nobody has updated it:

```bash
git fetch origin
expected_remote=$(git rev-parse origin/main)
git push --force-with-lease=main:$expected_remote origin codex/public-release:main
```

Align the local branch with the new public history:

```bash
git switch codex/public-release
git branch -f main codex/public-release
git switch main
```

## 5. GitHub settings before changing visibility

- Enable “Keep my email addresses private” and “Block command line pushes that
  expose my email.”
- Enable private vulnerability reporting, dependency alerts, Dependabot
  security updates, secret scanning, and push protection where available.
- Add branch protection for `main` and require the CI job.
- Confirm the repository's About text does not promise profits.
- Confirm Issues is the intended support channel.

Finally, change repository visibility under **Settings → General → Danger
Zone → Change repository visibility**. Re-run the public URL in a signed-out
browser and inspect the commit, file list, Actions result, license, and README.
