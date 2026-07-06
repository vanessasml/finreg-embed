# Releasing finreg-embed

## One-time setup

### 1. First push

```bash
git add -A
git commit -m "Initial release: finreg-embed 0.1.0"
git push -u origin master
```

### 2. Configure PyPI trusted publishing (no API tokens needed)

1. Create an account at https://pypi.org if you don't have one.
2. Go to https://pypi.org/manage/account/publishing/
3. Under "Add a new pending publisher", fill in:
   - PyPI project name: `finreg-embed`
   - Owner: `vanessasml`
   - Repository name: `finreg-embed`
   - Workflow name: `publish.yml`
   - Environment name: `pypi`
4. In GitHub: repo → Settings → Environments → New environment → name it `pypi`.

> If the name `finreg-embed` is already taken on PyPI, pick another name and
> update `[project] name` in `pyproject.toml`.

## Every release

1. Bump `version` in `pyproject.toml` (first release: leave at `0.1.0`).
2. Commit and push.
3. Tag and create a GitHub Release:

```bash
git tag v0.1.0
git push origin v0.1.0
gh release create v0.1.0 --title "v0.1.0" --generate-notes
# or create the release in the GitHub web UI from the tag
```

Publishing the GitHub Release triggers `.github/workflows/publish.yml`, which
builds the sdist + wheel and uploads them to PyPI. Verify at
https://pypi.org/project/finreg-embed/ and then:

```bash
pip install finreg-embed
```
