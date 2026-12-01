# Building and publishing these docs

The documentation is built with [Zensical](https://zensical.org/), the static site generator from the creators of Material for MkDocs. It reads the existing `mkdocs.yml` configuration, so the project keeps its MkDocs-style layout and navigation while Zensical generates the site. A GitHub Actions workflow builds pull requests strictly and publishes successful changes on `main` to GitHub Pages.

## Where things are

| Path | What |
|---|---|
| `mkdocs.yml` | Shared site configuration and navigation; Zensical uses the `classic` Material-compatible theme variant |
| `docs/` | The pages, in Markdown |
| `docs/requirements.txt` | Zensical and the lightweight dependencies needed to generate the CLI reference |
| `tools/gen_cli_docs.py` | Generates the command-line reference from the real `argparse` definitions |
| `.github/workflows/docs.yml` | The build and deploy workflow |

## Preview locally

The documentation tools are separate from the pipeline's dependencies (no PyTorch or speech models needed):

```bash
uv run --no-project --with-requirements docs/requirements.txt python tools/gen_cli_docs.py
uv run --no-project --with-requirements docs/requirements.txt zensical serve
```

Open <http://127.0.0.1:8000>. The page reloads as you save files. Run the generator again after changing command-line arguments or engine option definitions.

Without uv:

```bash
python -m venv .venv-docs && . .venv-docs/bin/activate
pip install -r docs/requirements.txt
python tools/gen_cli_docs.py
zensical serve
```

Run the same clean, strict build that CI runs before you push:

```bash
uv run --no-project --with-requirements docs/requirements.txt python tools/gen_cli_docs.py
uv run --no-project --with-requirements docs/requirements.txt zensical build --clean --strict
```

Strict mode makes broken links and other validation warnings fail the build. `--clean` clears Zensical's build cache.

## One-time setup for publishing

In the GitHub repository, open **Settings**, then **Pages**, and under **Build and deployment** set **Source** to **GitHub Actions**. After the first successful run of the **Docs** workflow on `main`, the site is at `https://mrhunsaker.github.io/whisper-obs-pipeline/`. If you fork the project, update `site_url`, `repo_url` and `repo_name` in `mkdocs.yml`.

## How the workflow behaves

| Event | What happens |
|---|---|
| Pull request touching docs, `mkdocs.yml`, `tools/`, `scripts/`, `run_all.py` or `CHANGELOG.md` | Generates the CLI reference and runs a clean strict Zensical build. Nothing is published |
| Push to `main` touching those paths | Generates the CLI reference, builds the site, uploads the Pages artifact and deploys it |
| Manual run (Actions tab, **Docs**, **Run workflow**) | Same as a push to `main` |

Only one deployment runs at a time. A new push waits for the running one instead of cancelling it.

## Generated pages

- **Command-line options** (`reference/cli.md`) is generated from the scripts' own `argparse` definitions by `tools/gen_cli_docs.py`. It includes the table of which engines apply which shared option, built from each engine's `supports` set. Run the script before building; it writes the Markdown file directly into `docs/reference/`. This replaces the former `mkdocs-gen-files` integration because Zensical does not execute arbitrary MkDocs plugins. To keep the build independent of PyTorch, scripts import their heavy libraries only inside functions.
- **Changelog** (`development/changelog.md`) includes the repository's `CHANGELOG.md` with the snippets extension, so there is one source of truth.

## Zensical compatibility notes

Zensical reads `mkdocs.yml` and preserves the standard `docs/` layout, but it does not run arbitrary MkDocs plugins. The old `gen-files` plugin has therefore been removed from the active configuration and its one generation task is now an explicit pre-build step. The theme uses the `classic` variant to retain the Material for MkDocs appearance. This branch intentionally keeps `mkdocs.yml` rather than introducing a separate `zensical.toml`, allowing the configuration to remain familiar and making a return to MkDocs straightforward.

## Writing conventions

These docs are meant to work well with screen readers, which suits a project built around recording one.

- **Headings are a real outline.** One H1 per page, then H2 and H3 in order. Do not skip levels.
- **Link text says where it goes.** "See [Fusing transcripts](../guide/fusion.md)", never "click here".
- **Every diagram has a text equivalent.** The Mermaid diagrams are supplementary; the same information is in the numbered list or paragraph next to each, which says so.
- **Tables have header rows** and are used for data, not layout. Keep cells short; put long explanations in the text.
- **No information in colour or images alone.** There are no screenshots; show terminal output as text in code blocks.
- **Show the command and what to expect.** Mark output as illustrative when the numbers are examples.
- **No emoji, no decorative symbols.** Admonitions (`!!! note`, `!!! tip`, `!!! warning`) are fine and announce their type.
- **The theme avoids instant navigation** so each page load is a normal page load and screen-reader focus and the page title behave predictably.
- Use relative links between pages, and keep file names lowercase with hyphens. The strict build checks them.

## Adding a page

1. Create `docs/<section>/<page>.md` starting with a single `# Title`.
2. Add it to `nav:` in `mkdocs.yml`. The nav is explicit, so a page that is not listed is not in the menu.
3. Link to it from a related page.
4. Build with `--strict`.

## Versioning

Zensical is currently in the `0.0.x` release series, so `docs/requirements.txt` constrains it to that compatible series. Review the release notes when updating the dependency; this branch is an evaluation and should not be merged until the strict build and rendered pages have been inspected.
