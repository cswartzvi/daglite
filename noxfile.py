# /// script
# dependencies = ["nox", "nox-uv"]
# ///

"""Development sessions for testing, type checking and formatting the planning model."""

import nox
import nox_uv

nox.options.default_venv_backend = "uv"
nox.options.sessions = ["test", "check", "lint"]

PYTHON_VERSIONS = ["3.11", "3.12", "3.13", "3.14", "3.14t"]


@nox_uv.session(python=PYTHON_VERSIONS, uv_groups=["test"], uv_all_extras=True)
def test(session: nox.Session) -> None:
    """Run the test suite with branch coverage and optional pytest arguments."""
    session.run(
        "python",
        "-m",
        "pytest",
        "--cov",
        "--cov-branch",
        "--cov-report=term-missing",
        *session.posargs,
    )


@nox_uv.session(uv_groups=["type_check"], uv_all_extras=True)
def check(session: nox.Session) -> None:
    """Check the source package with ty."""
    session.run("ty", "check", "src")


@nox_uv.session(uv_only_groups=["lint"])
def lint(session: nox.Session) -> None:
    """Apply available Ruff fixes and format the project in place."""
    session.run("ruff", "check", "--fix", ".")
    session.run("ruff", "format", ".")


@nox_uv.session(name="lint-check", uv_only_groups=["lint"])
def lint_check(session: nox.Session) -> None:
    """Check lint and formatting without changing files."""
    session.run("ruff", "check", ".")
    session.run("ruff", "format", "--check", ".")


@nox_uv.session(name="pre-commit", uv_groups=["dev"], uv_all_extras=True)
def pre_commit(session: nox.Session) -> None:
    """Run the configured hooks on all files with optional pre-commit arguments."""
    session.run("pre-commit", "run", "--all-files", *session.posargs)


# @nox_uv.session(name="docs-build", uv_groups=["docs"])
# def docs_build(session: nox.Session) -> None:
#     """Build the documentation with Sphinx."""
#     session.run("mkdocs", "build", *session.posargs)


# @nox_uv.session(name="docs-serve", uv_groups=["docs"])
# def docs_serve(session: nox.Session) -> None:
#     """Serve the documentation locally with live-reload."""
#     session.run("mkdocs", "serve", *session.posargs)


if __name__ == "__main__":
    nox.main()
