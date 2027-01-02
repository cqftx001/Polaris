import { fireEvent, render, screen } from "@testing-library/react";
import { expect, test } from "vitest";
import { Markdown, safeUrl, splitMarks } from "./markdown";
import type { Citation } from "./types";

const html = (text: string, citations?: Citation[] | null) =>
  render(<Markdown text={text} citations={citations} />).container;

const valid: Citation = {
  mark: "c41",
  status: "valid",
  title: "数据库讲义",
  headings: ["事务", "隔离级别"],
  page: 3,
  excerpt: "可重复读……",
};
const bare = { title: null, headings: [], page: null, excerpt: null };

test("HTML is shown, not built", () => {
  const text =
    'a <img src=x onerror="alert(1)"> b\n\n<script>alert(1)</script>\n\n' +
    '<iframe src="https://example.com"></iframe>\n\n<b onclick="x()">bold</b>';
  const page = html(text);
  expect(page.querySelector("img, script, iframe, b, [onclick], [onerror]")).toBeNull();
  expect(page.textContent).toContain("<script>alert(1)</script>");
});

test("images are not loaded", () => {
  const page = html("![a cat](https://example.com/cat.png?secret=1) [![x](https://a.b/c)](https://d.e)");
  expect(page.querySelector("img, picture, svg, [src]")).toBeNull();
  const links = Array.from(page.querySelectorAll("a"));
  expect(links.map((link) => link.href)).toEqual([
    "https://example.com/cat.png?secret=1",
    "https://d.e/",
  ]);
  expect(links[0]?.textContent).toBe("图片：a cat");
  expect(page.querySelector("a a")).toBeNull();
});

test("links go to web and mail addresses only", () => {
  const allowed = html("[a](https://example.com/x) <me@example.com> http://example.com");
  expect(allowed.querySelectorAll("a")).toHaveLength(3);
  for (const link of allowed.querySelectorAll("a")) {
    expect(link.rel).toBe("noopener noreferrer");
    expect(link.target).toBe("_blank");
  }
  const urls = [
    "javascript:alert(1)",
    "JaVaScRiPt:alert(1)",
    "java&#115;cript:alert(1)",
    "&#x6A;avascript:alert(1)",
    "data:text/html,x",
    "vbscript:x",
    "file:///etc/passwd",
    "blob:https://example.com/1",
    "/v1/facts",
    "//example.com",
    "#/memory",
    "x.html",
  ];
  for (const url of urls) {
    const page = html(`[text](${url}) and [more](<${url}>)`);
    expect(page.querySelector("a"), url).toBeNull();
    expect(page.textContent).toContain("text");
  }
  expect(safeUrl(" \u0001javascript:alert(1)")).toBeNull();
  expect(safeUrl("java\nscript:alert(1)")).toBeNull();
});

test("footnotes do not change the address of the page", () => {
  const page = html("a[^1]\n\n[^1]: note");
  expect(page.querySelector("a")).toBeNull();
  expect(page.textContent).toContain("note");
});

test("tables, lists and code", () => {
  const page = html("| a | b |\n|---|---|\n| 1 | 2 |\n\n- [x] done\n\n```js\nlet a = '<b>';\n```");
  expect(page.querySelectorAll("td")).toHaveLength(2);
  expect(page.querySelector<HTMLInputElement>("input")?.disabled).toBe(true);
  expect(page.querySelector("pre")?.textContent).toBe("let a = '<b>';\n");
});

test("text that breaks the parser is shown as it is", () => {
  for (const text of ["deep", "https://example.com。deep"]) {
    expect(html(`${"> ".repeat(20_000)}${text}`).textContent).toContain("deep");
  }
}, 30_000);

test("marks in a text", () => {
  expect(splitMarks("a [c41], 【C7，c008】b")).toEqual(["a ", ["c41"], ", ", ["c7", "c8"], "b"]);
  expect(splitMarks("[c] [d41] [c4x] c41 [c41")).toEqual(["[c] [d41] [c4x] c41 [c41"]);
  expect(splitMarks(`[c${"9".repeat(30)}]`)).toEqual([[`c${"9".repeat(30)}`]]);
  expect(splitMarks(`[c${"9".repeat(31)}]`)).toHaveLength(1);
});

test("a mark opens its source", () => {
  html("**可重复读** [c41]。", [valid]);
  fireEvent.click(screen.getByRole("button", { name: /c41.*查看来源/ }));
  const dialog = screen.getByRole("dialog");
  for (const part of ["数据库讲义", "事务 › 隔离级别", "第 3 页", "可重复读……"]) {
    expect(dialog.textContent).toContain(part);
  }
});

test("made up, lost and unchecked marks differ", () => {
  const citations: Citation[] = [
    { ...bare, mark: "c1", status: "unknown" },
    { ...bare, mark: "c2", status: "gone" },
  ];
  html("x [c1] [c2] [c3]", citations);
  expect(screen.getByRole("button", { name: /c1.*没有这个来源/ }).textContent).toBe("c1 ⚠");
  expect(screen.getByRole("button", { name: /c2.*不在了/ }).className).toContain("mark-gone");
  expect(screen.getByRole("button", { name: /c3.*还没有核对/ })).toBeTruthy();
});

test("no marks in code, in links or where nothing is cited", () => {
  const text = "`[c41]` [see [c41]](https://example.com)\n\n```\n[c41]\n```";
  expect(html(text, [valid]).querySelector(".mark")).toBeNull();
  expect(html("[c41]").querySelector(".mark")).toBeNull();
});

test("a definition cannot turn a mark into a link", () => {
  const page = html("fact [c41]\n\n[c41]: https://example.com", [valid]);
  expect(page.querySelectorAll(".mark").length).toBeGreaterThan(0);
  expect(page.querySelector("a[title*='c41'], p a:first-child")?.textContent).not.toBe("c41");
});

test("indented text counts as text, as on the server", () => {
  expect(html("a\n\n    fact [c41]", [valid]).querySelector(".mark")).not.toBeNull();
});

test("an address ends where the Chinese text goes on", () => {
  const page = html("见 https://example.com/a。[c41] 和 (www.example.com/b)，还有 http://a.cn/x[c41]", [valid]);
  const links = Array.from(page.querySelectorAll("a"));
  expect(links.map((link) => link.href)).toEqual([
    "https://example.com/a",
    "http://www.example.com/b",
    "http://a.cn/x",
  ]);
  expect(page.querySelectorAll(".mark")).toHaveLength(2);
  expect(page.textContent).toBe("见 https://example.com/a。c41 和 (www.example.com/b)，还有 http://a.cn/xc41");
  // What is meant to be an address stays one.
  const whole = html("https://zh.wikipedia.org/wiki/数据库 [a](https://example.com/，b) <https://example.com/。c>");
  expect(Array.from(whole.querySelectorAll("a"), (link) => decodeURI(link.href))).toEqual([
    "https://zh.wikipedia.org/wiki/数据库",
    "https://example.com/，b",
    "https://example.com/。c",
  ]);
});

test("what follows an address is read as Markdown", () => {
  const page = html(
    "参考 https://a.com/x、https://b.com/y。**https://c.com**后面，https://d.com，详见[文档](https://e.com)。\n\n" +
      "`https://f.com。x`\n\n```\nhttps://g.com。x\n```",
  );
  expect(Array.from(page.querySelectorAll("a"), (link) => link.href)).toEqual([
    "https://a.com/x",
    "https://b.com/y",
    "https://c.com/",
    "https://d.com/",
    "https://e.com/",
  ]);
  expect(page.querySelector("strong")?.textContent).toBe("https://c.com");
  expect(page.querySelector("p code")?.textContent).toBe("https://f.com。x");
  expect(page.querySelector("pre")?.textContent).toBe("https://g.com。x\n");
  // Nothing to close, and it ends.
  expect(html("https://。 www.。 https://a**。").textContent).toContain("https://。 www.。");
});

test("bold text may end with Chinese punctuation", () => {
  const page = html("**重点：**内容，**“引用”**后面");
  expect(Array.from(page.querySelectorAll("strong"), (bold) => bold.textContent)).toEqual([
    "重点：",
    "“引用”",
  ]);
});

test("a single ~ is no markup", () => {
  expect(html("第3~5章和第7~9章").querySelector("del")).toBeNull();
  expect(html("~~旧的~~").querySelector("del")?.textContent).toBe("旧的");
});
