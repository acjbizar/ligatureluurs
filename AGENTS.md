# Repository conventions

## Python paths

- Resolve repository-relative input, output, configuration, cache and build paths against the repository root, never the caller's current working directory.
- Locate the root from the script's location (for scripts in `tools/`, use `Path(__file__).resolve().parents[1]`).
- Use `tools/project_paths.py` for path resolution. Both default paths and user-supplied relative CLI paths follow the same convention. Preserve support for absolute paths.
- Use explicit absolute paths or an explicit repository-root `cwd` for subprocesses. Do not rely on `os.chdir()` or the caller's working directory.
- Preserve established output directory conventions unless a change is requested.
- Test scripts from the root, `tools/`, and an unrelated working directory.
