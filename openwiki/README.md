---
type: Reference
title: "openwiki/"
description: Agent-facing map of the generated openwiki/ tree — the public-vs-agent-only split, how agents should use it, and how public pages reach docs/ for GitHub Pages via scripts/publish_openwiki_to_docs.py.
tags: [openwiki, agent-routing, publishing, docs]
openwiki_generated: true
verified:
  - by: openwiki/0.9.0
    at: 2026-12-16T03:18:30.098Z
sources:
  - id: openwiki-source-d558e38ccd1b08e055e4f3f5
    resource: repo://.github/workflows/docs.yml
  - id: openwiki-source-6d4b4e707b8d60b6ccfa3425
    resource: repo://.github/workflows/openwiki-update.yml
  - id: openwiki-source-8037e2358a2c4f9b2c722a11
    resource: repo://AGENTS.md
  - id: openwiki-source-a2371d6362e5db4bc834ad03
    resource: repo://CLAUDE.md
  - id: openwiki-source-757f2a5291d89612677f740d
    resource: repo://mkdocs.yml
  - id: openwiki-source-05c3bec64c5e68a936893998
    resource: repo://scripts/publish_openwiki_to_docs.py
  - id: openwiki-source-520d5b3faa1258b05cf94e0e
    resource: repo://tests/test_publish_openwiki_to_docs.py
generated: { by: "openwiki/0.9.0", at: "2026-12-16T03:18:30.098Z" }
---

# openwiki/

Generated documentation tree for coding agents, produced by
[OpenWiki](https://docs.langchain.com/oss/openwiki/overview). The public
documentation is the same single site GitHub Pages serves from `docs/` —
this tree is not a Wiki tab and has no `/wiki/` URL. This page maps the
tree: what is public, what is agent-only, and how pages get published.

## How Agents Use This Tree

Per [AGENTS.md](../AGENTS.md) — included by [CLAUDE.md](../CLAUDE.md) —
this tree is optional just-in-time context, not required startup reading:
do not enumerate, preload, or search it at task start. Reach for
`openwiki_search`, then `openwiki_read` of the relevant complete sections,
only when the user asks for it, when unfamiliar architecture or dependency
behavior materially affects the task, or when source inspection leaves an
important uncertainty — and stop once the question is grounded. On
`workspace_required`, ask which listed workspace to use and retry with its
ID; use `openwiki_list_workspaces` or `openwiki_list_wikis` when workspace
membership itself needs discovering. If the retrieval tools are
unavailable, start at [quickstart.md](quickstart.md) and follow its links
instead. Source code and tests stay authoritative; unknowns in the brief
are verification gaps, not requirements.

Do not hand-edit generated pages unless explicitly asked. Refresh them
through the documented maintenance process — the
[OpenWiki Update workflow](../.github/workflows/openwiki-update.yml) —
and check its configuration and completed runs before relying on
automatic updates.

## Public vs Agent-Only

The publishable set is explicit: the 18 paths in `PUBLIC_PATHS` in
[scripts/publish_openwiki_to_docs.py](../scripts/publish_openwiki_to_docs.py)
— `index.md` plus 17 pages under `getting-started/`, `concepts/`,
`configuration/`, `integrations/`, and `advanced/` — matching the
`mkdocs.yml` nav and the Public Paths list in [INSTRUCTIONS.md](INSTRUCTIONS.md),
which forbids inventing a `/wiki/` URL, a Wiki tab, or a second nav. Two
areas are docs-only and are never generated under `openwiki/`:
`docs/api/` (the mkdocstrings API reference) and `docs/upgrading/0.5.md`.

Everything else here is agent-only and never published: `testing/`
(pytest markers and contract tests), [INSTRUCTIONS.md](INSTRUCTIONS.md)
(the user-authored brief OpenWiki reads on every run and must not rewrite
on `--init` or `--update`), `quickstart.md` (the agent routing map — not
the public getting-started quickstart), this README, and run metadata
(`.run.json`, `.page-manifest.json`, `.last-update.json`, `.claims/`).

## How Pages Reach docs/

```mermaid
flowchart TD
    A["OpenWiki Update workflow runs on merge, cron, or manual dispatch"]
    B["openwiki_update.sh rotates free OpenRouter models and runs openwiki code --update"]
    C["publish_openwiki_to_docs.py copies PUBLIC_PATHS into docs"]
    D["Pull request on openwiki/update branch with openwiki, docs, AGENTS.md, CLAUDE.md"]
    E["GitHub Pages builds docs with MkDocs on merge to main"]
    A --> B
    B --> C
    C --> D
    D --> E
```

Generation to deployment: the update workflow produces pages, the publish
script copies the public set into `docs/`, and GitHub Pages ships `docs/`
after merge.

1. **Generate.** The [OpenWiki Update workflow](../.github/workflows/openwiki-update.yml)
   runs on merge to `main`, on a daily cron, and on manual dispatch. It
   rotates free OpenRouter `:free` models via `scripts/openwiki_update.sh`
   (repository secret `OPENROUTER_API_KEY`), checks out full history
   (`fetch-depth: 0`) so `openwiki code --update` can diff against the last
   documented commit, and runs the update.
2. **Publish.** `python3 scripts/publish_openwiki_to_docs.py` copies only
   `PUBLIC_PATHS` into `docs/`, stripping OKF frontmatter and rewriting
   `openwiki/` hrefs to MkDocs-relative paths. It leaves `docs/api/`,
   `docs/assets/`, and `docs/stylesheets/` alone, skips OKF
   `# Files` / `# Directories` listings (so a listing `index.md` never
   overwrites the real Home page), logs and skips missing files, and
   exits nonzero if `openwiki/` or `docs/` is missing.
   [Tests](../tests/test_publish_openwiki_to_docs.py) pin this behavior and
   assert every `PUBLIC_PATHS` entry appears in the `mkdocs.yml` nav.
3. **Land via PR.** Generated changes to `openwiki/`, `docs/`,
   `AGENTS.md`, and `CLAUDE.md` go up as a pull request on the
   `openwiki/update` branch — never pushed straight to `main`.
4. **Deploy.** On merge, the [docs workflow](../.github/workflows/docs.yml)
   builds `docs/` with `mkdocs build --strict` and deploys to GitHub
   Pages. `openwiki/` itself is never deployed.

Adding a public page means updating all three lists — `mkdocs.yml` nav,
`PUBLIC_PATHS`, and the brief's Public Paths. An unlisted page is silently
ignored by the publisher.

## Start Here

- [quickstart.md](quickstart.md) — routing map: pick the entry page for
  reader questions, pipeline work, or Rust parity work.
- [INSTRUCTIONS.md](INSTRUCTIONS.md) — the brief: public paths, voice
  rules, and invariants agents must preserve.
