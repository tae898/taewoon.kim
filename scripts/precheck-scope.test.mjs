import assert from "node:assert/strict";
import test from "node:test";
import { postPages, postRoute, prPages } from "./precheck-scope.mjs";

const file = "src/content/blog/2024-11-12-1+1.md";
const route = "/2024/11/12/1+1/";
const record = `:100644 100644 ${"a".repeat(40)} ${"b".repeat(40)} M\0${file}\0`;

test("only one ordinary post edit narrows the run", () => {
  assert.equal(postRoute(record), route);
  for (const diff of [
    "",
    record.slice(0, -1),
    record + record,
    record + record.replace(file, "src/styles/global.css"),
    record.replace("100644", "120000"),
    record.replace(" M", " A"),
    record.replace(" M", " D"),
    record.replace(" M", " R100"),
    record.replace(file, "src/content/blog/bad.md"),
    record.replace(file, file + "\n"),
    record.replace(file, file.replace("1+1", "post;echo")),
  ]) {
    assert.equal(postRoute(diff), null);
  }
});

test("render the post, both card listings, and distinct filtered views", () => {
  const sitemap = ["/", "/blog/", route, "/tags/c/", "/tags/open-source/"];
  const c = '<a class="tag" href="/?tag=c#blog">';
  const html = c + c + '<a class="tag" href="/?tag=open-source#blog">';
  assert.deepEqual(postPages(route, html, sitemap), ["/", "/blog/", route, "/?tag=c#blog", "/?tag=open-source#blog"]);
  assert.equal(postPages(route, html, sitemap.filter((page) => page !== route)), null);
  assert.equal(postPages(route, html, sitemap.slice(0, -1)), null);
  assert.equal(postPages(route, "", sitemap), null);
  assert.equal(postPages(route, c.replace("/?tag=c", "//other.site/"), sitemap), null);
});

test("manual runs, schedules, and missing or mismatched PR metadata fall back", () => {
  const env = {
    GITHUB_EVENT_NAME: "pull_request",
    PRECHECK_BASE: "a".repeat(40),
    PRECHECK_HEAD: "b".repeat(40),
    GITHUB_SHA: "c".repeat(40),
  };
  for (const change of [
    { GITHUB_EVENT_NAME: "workflow_dispatch" },
    { GITHUB_EVENT_NAME: "schedule" },
    { PRECHECK_BASE: undefined },
    { PRECHECK_HEAD: "-bad" },
    {},
  ]) {
    assert.equal(prPages([], { ...env, ...change }), null);
  }
});
