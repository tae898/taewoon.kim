import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";

// Only a single regular-file edit can narrow the run. Raw, NUL-delimited
// records keep unusual filenames intact and expose mode and status changes.
export function postRoute(diff) {
  const [record, file, end, ...rest] = diff.split("\0");
  if (end !== "" || rest.length || !/^:100644 100644 [a-f0-9]{40} [a-f0-9]{40} M$/.test(record)) return null;
  const post = /^src\/content\/blog\/(\d{4})-(\d{2})-(\d{2})-([a-z0-9][a-z0-9+-]*)\.md$/.exec(file);
  if (!post) return null;
  const [, year, month, day, slug] = post;
  return `/${year}/${month}/${day}/${slug}/`;
}

// The tag pages redirect to filtered home views. Read the actual slugs
// from the built post so aliases and punctuation follow Astro's rules.
export function postPages(route, html, sitemap) {
  const pages = new Set(["/", "/blog/", route]);
  if (![...pages].every((page) => sitemap.includes(page))) return null;
  const links = [...html.matchAll(/<a class="tag" href="([^"]*)"/g)];
  if (!links.length) return null;
  for (const [, href] of links) {
    const tag = /^\/\?tag=([a-z0-9-]+)#blog$/.exec(href);
    if (!tag || !sitemap.includes(`/tags/${tag[1]}/`)) return null;
    pages.add(href);
  }
  return [...pages];
}

export function prPages(sitemap, env = process.env) {
  const { PRECHECK_BASE: base, PRECHECK_HEAD: head, GITHUB_SHA: merge } = env;
  if (env.GITHUB_EVENT_NAME !== "pull_request") return null;
  if (![base, head, merge].every((sha) => /^[a-f0-9]{40}$/.test(sha))) return null;

  const git = (...args) => execFileSync("git", args, { encoding: "utf8", stdio: "pipe" });
  try {
    // The first parent is the base actually used to build this merge.
    if (git("rev-list", "--parents", "-n", "1", "HEAD").trim() !== `${merge} ${base} ${head}`) return null;
    const route = postRoute(git("diff", "--raw", "--no-abbrev", "--no-renames", "-z", base, merge, "--"));
    if (!route) return null;
    return postPages(route, readFileSync(`dist${route}index.html`, "utf8"), sitemap);
  } catch {
    return null;
  }
}
