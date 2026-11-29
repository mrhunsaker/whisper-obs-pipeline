# Building and publishing these docs

The documentation is a [MkDocs](https://www.mkdocs.org/) site using the [Material](https://squidfunk.github.io/mkdocs-material/) theme. It is built and published to GitHub Pages by a GitHub Action whenever documentation changes reach the `main` branch.

## Where things are

| Path | What |
|---|---|
| `mkdocs.yml` | Site configuration and navigation |
| `docs/` | The pages, in Markdown |
| `docs/requirements.txt` | Pinned documentation dependencies |
| `tools/gen_cli_docs.py` | Generates the command-line reference at build time |
| `.github/workflows/docs.yml` | The build and deploy workflow |

## Preview locally

The documentation tools are separate from the pipeline's dependencies (no PyTorch needed):

```bash
uv run --no-project --with-requirements docs/requirements.txt mkdocs serve
```

Open <http://127.0.0.1:8000>. The page reloads as you save files. Without uv:

```bash
python -m venv .venv-docs && . .venv-docs/bin/activate
pip install -r docs/requirements.txt
mkdocs serve
```

Run the same strict build that CI runs before you push:

```bash
uv run --no-project --with-requirements docs/requirements.txt mkdocs build --strict
```

`--strict` turns every warning, such as a broken link, into an error.

## One-time setup for publishing

In the GitHub repository, open **Settings**, then **Pages**, and under **Build and deployment** set **Source** to **GitHub Actions**. After the first successful run of the **Docs** workflow, the site is at `https://<user>.github.io/<repository>/`, which for this project is `https://mrhunsaker.github.io/whisper-obs-pipeline/`. If you fork the project, update `site_url`, `repo_url` and `repo_name` in `mkdocs.yml`.

## How the workflow behaves

| Event | What happens |
|---|---|
| Pull request touching docs, `mkdocs.yml`, `tools/`, `scripts/`, `run_all.py` or `CHANGELOG.md` | Builds with `--strict` to catch problems. Nothing is published |
| Push to `main` touching those paths | Builds, uploads the site as a Pages artifact, and deploys it |
| Manual run (Actions tab, **Docs**, **Run workflow**) | Same as a push to `main` |

Only one deployment runs at a time. A new push waits for the running one instead of cancelling it.

## Generated pages

- **Command-line options** (`reference/cli.md`) is generated from the scripts' own `argparse` definitions by `tools/gen_cli_docs.py` through the `mkdocs-gen-files` plugin. It includes the table of which engines apply which shared option, built from each engine's `supports` set. You never edit it; change the code and the page follows. To keep the build independent of PyTorch, scripts import their heavy libraries only inside functions.
- **Changelog** (`development/changelog.md`) includes the repository's `CHANGELOG.md` with the snippets extension, so there is one source of truth.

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

## Pinned versions

`docs/requirements.txt` limits MkDocs to the 1.x series and Material to 9.x. Both projects have signalled big changes ahead (Material is moving to maintenance mode, and MkDocs 2.0 is expected to break theme and plugin compatibility), so the pins stop a surprise upgrade from breaking the build. Check the current status of both projects when you revisit them.
