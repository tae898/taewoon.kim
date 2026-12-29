# taewoon.kim

Personal website built with Astro.

## Development

```bash
npm ci
npm run dev
```

## Blog images

Set `cover-img` to the full image. If it has a 2:1 aspect ratio, the home page card can reuse it. For other ratios, set `thumbnail-img` to a separate 2:1 image that keeps the whole subject in view.

## Checks

```bash
npm run precheck
```

Runs the Astro type check (`npm run typecheck`), the production build, every URL in the sitemap, and the built site on six devices (360, 390, 768, 984, 1280 and 1920 px wide): no horizontal overflow, no console error, exactly one h1, no broken image, an alt on every image, and no cover or illustration cut off by the box it is shown in. It takes a few minutes and needs `uv` and a Chromium (`uvx --from playwright==1.55.0 playwright install chromium`, or set `PLAYWRIGHT_CHROME`).

The full browser run checks all non-tag sitemap pages and two tag redirects in light mode, plus the home, blog, contact, privacy, and computer vision pages in dark mode. It runs locally and on manual dispatch. The weekly workflow (`precheck-weekly.yml`) calls `precheck.yml` for the full run.

Every site pull request checks types, builds the site, requests every sitemap URL, and checks internal links across all built pages. When the PR merge differs from its base by just one existing blog post, the light checks cover that post, home, the blog index, and the post's filtered tag views. All six devices and the five dark checks still run. Additions, deletions, shared changes, and uncertain diffs trigger the full browser run. The deploy workflow runs only after a push to `main`.

If you change how CI selects pages for a pull request or when it falls back to the full site, run these tests separately. They need no browser, and `npm run precheck` skips them.

```bash
node --test scripts/precheck-scope.test.mjs
```

## Build

```bash
npm run build
```

The production build is emitted to `dist/`.

## Deployment

GitHub Pages is configured through GitHub Actions. The workflow lives in `.github/workflows/deploy.yml` and publishes the built `dist/` output.

Keep the repository Pages source set to `GitHub Actions`.
