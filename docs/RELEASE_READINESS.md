# Release Readiness — `rschunk` v0.1.0

**Target version:** `0.1.0`
**PyPI package name check:** `https://pypi.org/pypi/rschunk/json` returned **HTTP 404** on 2026-12-28 (appears unclaimed; final availability is only confirmed at publish time).
**Current publication status:** **Not published** — awaiting owner approval, Git identity confirmation, and PyPI Trusted Publisher setup.

---

## 1. Metadata Audit (`pyproject.toml` & `Cargo.toml`)

| Field | Value | Status |
| --- | --- | --- |
| Name | `rschunk` | Consistent across Cargo, pyproject, Python module, and repo |
| Version | `0.1.0` | Aligned in `Cargo.toml` and `pyproject.toml` |
| License | `MIT` (`LICENSE` included) | Verified via `maturin sdist` + `twine check` |
| Requires-Python | `>=3.10` | Matches classifiers (3.10–3.13) |
| Runtime deps | `[]` (zero dependencies) | `orjson`, `datasets`, `psutil`, `matplotlib` stay in optional extras |
| Type info | `python/rschunk/_rschunk.pyi` + `py.typed` | Verified present inside built wheel |
| URLs | `https://github.com/awanmh/rschunk` | Valid repository URL |

## 2. Platform Verification Status

| Platform | Local Build & Test | GitHub Actions CI Matrix | Claim Allowed in v0.1.0 |
| --- | --- | --- | --- |
| Linux `x86_64` (CPython 3.12, WSL2 Ubuntu 24.04) | **Verified** (wheel, sdist, `twine check`, clean venv install, `pytest` 33/33) | Configured (`ubuntu-latest`, py3.10/3.12/3.13) — pending push | **Verified locally** |
| Windows `x64` | Not built locally (no MSVC Build Tools installed) | Configured (`windows-latest`, py3.10/3.12/3.13) — pending push | **Pending CI verification** |
| macOS `x86_64` / `arm64` | Not built locally | Configured (`macos-latest`, py3.10/3.12/3.13) — pending push | **Pending CI verification** |
| Linux `aarch64` | Not built locally | Configured in `release.yml` (`ubuntu-24.04-arm`) — pending tag run | **Pending CI verification** |

Do **not** advertise Windows or macOS wheels as verified until the remote GitHub Actions matrix passes.

## 3. Remote CI Status

- Commit `f3f308e` CI run #1: **FAILED** (`maturin develop --release` lacked an active virtualenv).
- Fix applied locally in `.github/workflows/ci.yml` (uses `maturin build --release`, clean `.venv-test` wheel install, `pytest`, and `twine check`).
- **Remote status:** Not yet pushed; **not** marked passed until GitHub Actions runs on the updated commit.

## 4. Git Identity Note

- Existing commit `f3f308e` used global `~/.gitconfig`: `Aurix Prop Firm AI <aurix@propfirm.local>`.
- Repo-local identity has **not** been invented. Owner should set repo-local identity before committing/tagging:
  ```bash
  git config user.name "<Your Name>"
  git config user.email "<your-verified-email@users.noreply.github.com>"
  ```
- Existing published commit `f3f308e` was **not** amended or force-pushed.

## 5. Manual PyPI Trusted Publishing Steps (Owner Only)

`.github/workflows/release.yml` uses **PyPI Trusted Publishing (OIDC)** — zero API tokens or repository secrets required.

1. Push the release commit to `main` and confirm all matrix jobs in `.github/workflows/ci.yml` pass on GitHub Actions.
2. Create an account/project pending publisher on https://pypi.org/manage/account/publishing/ :
   - **PyPI Project Name:** `rschunk`
   - **Owner:** `awanmh`
   - **Repository name:** `rschunk`
   - **Workflow name:** `release.yml`
   - **Environment name:** `pypi`
3. In GitHub repository settings (**Settings → Environments**), create an environment named `pypi` (optionally requiring manual reviewer approval).
4. Once approved, tag and push `v0.1.0`:
   ```bash
   git tag -a v0.1.0 -m "rschunk v0.1.0"
   git push origin main --tags
   ```
5. Verify the uploaded wheels (`manylinux`, Windows, macOS, sdist) appear at `https://pypi.org/project/rschunk/0.1.0/` and test `pip install rschunk==0.1.0` in a clean environment.
