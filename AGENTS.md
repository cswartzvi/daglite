# Development Guidelines

## Environment

- Use `uv` for dependency and environment management.
- Use `uv run` for all Python commands.
- Do not modify `uv.lock` unless required by intentional dependency changes.
- Avoid introducing new dependencies when existing dependencies or the
  standard library provide a reasonable solution.

## Code Quality

- Follow existing architectural conventions and naming patterns.
- Provide complete type annotations for public APIs and wherever practical
  for internal implementations.
- Use Google-style docstrings with descriptive verbs (e.g., "Returns the
  calculated distance.").
- Avoid duplicating type annotations in docstrings.
- Prefer composition over inheritance.
- Favor readable, straightforward implementations.
- Avoid unnecessary abstractions and over-engineering.
- Prefer early returns and guard clauses over deeply nested control flow.
- Preserve backward compatibility unless explicitly instructed otherwise.
- Avoid suppressing linting and type-checking errors without justification.

## Testing

- Use pytest with coverage.
- Include regression tests for bug fixes.
- Include tests for new functionality and relevant edge cases.
- Test observable behavior rather than implementation details.
- Do not weaken existing tests to accommodate changes.
- Keep tests deterministic and independent whenever practical.

## Validation

Before completing a task, run:

- `uv run pytest --cov`
- `uv run ruff check .`
- `uv run ruff format --check .`
- `uv run ty check`

Resolve failures introduced by the changes.

Report any pre-existing failures, skipped checks, or environmental
limitations. Do not claim that validation succeeded if it was not run.

## Scope

- Keep changes focused on the assigned task.
- Avoid unrelated refactoring, formatting, and cleanup.
- Review existing implementations before introducing new patterns.
- Do not modify public APIs or architectural boundaries outside the
  scope of the assigned task.
- Document significant assumptions and design decisions.

## Pull Requests

- Create a dedicated branch for each independent task.
- Use concise, descriptive titles and descriptions.
- Follow the user's writing style when examples are available.
- Reference the relevant GitHub issue when applicable.
- Summarize changes, significant design decisions, and validation results.
- Identify any remaining limitations or follow-up work.
- Never merge a pull request without explicit approval.