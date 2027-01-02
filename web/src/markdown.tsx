// Markdown from a model, a document or a web page. None of it is trusted: HTML is shown as the
// text that it is, nothing is loaded, and links go to web and mail addresses only.

import type { Link, Nodes, Parents, PhrasingContent, Root, Text } from "mdast";
import { Component, createContext, memo, type ReactNode, useContext, useState } from "react";
import ReactMarkdown, { type Components } from "react-markdown";
import cjkFriendly from "remark-cjk-friendly";
import remarkGfm from "remark-gfm";
import remarkParse from "remark-parse";
import { unified } from "unified";
import { Dialog } from "./Dialog";
import type { Citation } from "./types";

// Parsing takes too long beyond this, and it would be done again for each piece that arrives.
const MAX_CHARS = 100_000;

const PROTOCOLS = ["http:", "https:", "mailto:"];

/** The address if a link may go there. No relative ones: they would be about this page. */
export function safeUrl(url: string): string | null {
  try {
    const parsed = new URL(url);
    return PROTOCOLS.includes(parsed.protocol) ? parsed.href : null;
  } catch {
    return null;
  }
}

// As in rag/citations.py.
const NUMBER = "[cC][0-9]{1,30}";
const MARK = new RegExp(`[\\[【]\\s*(${NUMBER}(?:[\\s,，、;；]+${NUMBER})*)\\s*[\\]】]`, "g");

/** The text in pieces: strings, and lists of marks such as "c41". */
export function splitMarks(text: string): (string | string[])[] {
  const pieces: (string | string[])[] = [];
  let end = 0;
  for (const match of text.matchAll(MARK)) {
    if (match.index > end) pieces.push(text.slice(end, match.index));
    pieces.push((match[1]?.match(/[0-9]+/g) ?? []).map((digits) => `c${BigInt(digits)}`));
    end = match.index + match[0].length;
  }
  if (end < text.length) pieces.push(text.slice(end));
  return pieces;
}

/**
 * Makes the parser read what the server reads when it checks the citations: no HTML, no indented
 * code and no link definitions, which could turn a mark into a link.
 */
function remarkPlain(this: { data: () => object }) {
  const data = this.data() as { micromarkExtensions?: object[] };
  data.micromarkExtensions ??= [];
  data.micromarkExtensions.push({
    disable: { null: ["htmlFlow", "htmlText", "codeIndented", "definition"] },
  });
}

// Where an address in a Chinese text ends: at its punctuation, at a citation mark or at **.
const ADDRESS_END = /[\u3000-\u303f\uff00-\uffef“”‘’…—]|\[[cC][0-9]|\*\*/;
const MAX_PASSES = 10; // each parses the whole text
const OPEN_ENDED = new RegExp(`(https?://|www\\.)[^\\s<>]*?(${ADDRESS_END.source})`, "i");

/**
 * An address without brackets goes on until a space, which Chinese does not have. This puts
 * brackets around the address, so that the parser reads what comes after it.
 */
function closeAddresses(source: string): string {
  // What a cut sets free may have the next address.
  for (let pass = 0; pass < MAX_PASSES && OPEN_ENDED.test(source); pass++) {
    const cuts = openAddresses(PARSER.parse(source), source);
    if (!cuts.length) break;
    for (const { start, address } of cuts.reverse()) {
      const closed = /^www\./i.test(address) ? `[${address}](<http://${address}>)` : `<${address}>`;
      source = source.slice(0, start) + closed + source.slice(start + address.length);
    }
  }
  return source;
}

interface Address {
  start: number;
  address: string;
}

function openAddresses(node: Nodes, source: string): Address[] {
  if (node.type !== "link") {
    return "children" in node ? node.children.flatMap((child) => openAddresses(child, source)) : [];
  }
  const start = node.position?.start.offset;
  const text = node.children[0];
  // Not [text](address) and <address>, whose end is clear.
  if (start === undefined || text?.type !== "text" || !source.startsWith(text.value, start)) {
    return [];
  }
  const end = text.value.search(ADDRESS_END);
  if (end < 0) return [];
  // As GFM does at the end of an address.
  let address = text.value.slice(0, end).replace(/[?!.,:;*_~'"]+$/, "");
  if (address.endsWith(")") && !address.includes("(")) address = address.slice(0, -1);
  return /^(https?:\/\/|www\.)./i.test(address) ? [{ start, address }] : [];
}

/** Images become links, so that opening an answer tells nobody anything. */
function remarkImages() {
  return (tree: Root) => replace(tree, false, imageAsLink);
}

/** Marks become <cite> elements. Not in code, whose text is no text node, and not in links. */
function remarkCitations() {
  return (tree: Root) =>
    replace(tree, false, (node, inLink) =>
      node.type === "text" && !inLink ? withMarks(node) : null,
    );
}

type Replacement = (node: Nodes, inLink: boolean) => PhrasingContent[] | null;

function replace(parent: Parents, inLink: boolean, by: Replacement): void {
  const children = parent.children as Nodes[];
  parent.children = children.flatMap((node) => {
    if ("children" in node) replace(node, inLink || node.type === "link", by);
    return by(node, inLink) ?? [node];
  }) as typeof parent.children;
}

function imageAsLink(node: Nodes, inLink: boolean): PhrasingContent[] | null {
  if (node.type !== "image") return null;
  const text: Text = { type: "text", value: `图片：${node.alt || node.url}` };
  const link: Link = { type: "link", url: node.url, children: [text] };
  return inLink ? [text] : [link];
}

function withMarks(node: Text): PhrasingContent[] {
  return splitMarks(node.value).flatMap((piece) =>
    typeof piece === "string"
      ? [{ type: "text" as const, value: piece }]
      : piece.map((mark) => ({
          type: "text" as const,
          value: mark,
          data: { hName: "cite", hChildren: [{ type: "text" as const, value: mark }] },
        })),
  );
}

const CitationContext = createContext<Citation[] | null>(null);

function Mark({ children }: { children?: ReactNode }) {
  const citations = useContext(CitationContext);
  const [open, setOpen] = useState(false);
  const mark = String(children);
  const found = citations?.find((citation) => citation.mark === mark);
  const status = found?.status ?? "unchecked";
  const label = {
    valid: "查看来源",
    unknown: "没有这个来源",
    gone: "来源的内容已经不在了",
    unchecked: "还没有核对",
  }[status];
  return (
    <>
      <button
        type="button"
        className={`mark mark-${status}`}
        aria-label={`引用 ${mark}：${label}`}
        title={label}
        onClick={() => setOpen(true)}
      >
        {mark}
        {status === "unknown" && " ⚠"}
        {status === "gone" && " –"}
      </button>
      {open && (
        <Dialog title={`引用 ${mark}`} onClose={() => setOpen(false)}>
          <Source citation={found} checked={citations !== null} />
        </Dialog>
      )}
    </>
  );
}

function Source({ citation, checked }: { citation?: Citation; checked: boolean }) {
  if (!citation) {
    return <p>{checked ? "这个引用没有核对。" : "回答结束后，服务器会核对这个引用。"}</p>;
  }
  if (citation.status === "unknown") {
    return (
      <p className="warning">
        ⚠ 这个对话里没有检索到过这段内容，编号是模型自己写的。不要相信它所标注的说法。
      </p>
    );
  }
  if (citation.status === "gone") {
    return <p>模型确实看过这段内容，但服务器没有保存它的细节，现在无法显示。</p>;
  }
  return (
    <>
      <dl className="source">
        <dt>文档</dt>
        <dd>{citation.title}</dd>
        {citation.headings.length > 0 && (
          <>
            <dt>标题</dt>
            <dd>{citation.headings.join(" › ")}</dd>
          </>
        )}
        {citation.page !== null && (
          <>
            <dt>页码</dt>
            <dd>第 {citation.page} 页</dd>
          </>
        )}
      </dl>
      <blockquote>{citation.excerpt}</blockquote>
      <p className="hint">引用只说明这段话出自哪里，不保证它支持回答里的说法。</p>
    </>
  );
}

const components: Components = {
  a: ({ href, children }) =>
    href ? (
      <a href={href} title={href} target="_blank" rel="noopener noreferrer">
        {children}
      </a>
    ) : (
      <span>{children}</span>
    ),
  img: () => null, // there are none left, see remarkImages
  cite: ({ children }) => <Mark>{children}</Mark>,
  pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
  table: ({ children }) => (
    <div className="table">
      <table>{children}</table>
    </div>
  ),
};

function CodeBlock({ children }: { children?: ReactNode }) {
  const [block, setBlock] = useState<HTMLPreElement | null>(null);
  return (
    <div className="code">
      <CopyButton text={() => block?.textContent ?? ""} />
      <pre ref={setBlock}>{children}</pre>
    </div>
  );
}

export function CopyButton({ text }: { text: () => string }) {
  const [copied, setCopied] = useState(false);
  if (!navigator.clipboard) return null; // not over plain HTTP from another computer
  const copy = async () => {
    await navigator.clipboard.writeText(text());
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };
  return (
    <button type="button" className="copy" onClick={() => void copy().catch(() => {})}>
      {copied ? "已复制" : "复制"}
    </button>
  );
}

// A single ~ is common in Chinese: 3~5 章.
const GFM: [typeof remarkGfm, { singleTilde: boolean }] = [remarkGfm, { singleTilde: false }];
// Without cjkFriendly, **重点：**内容 is not bold: the ** stand beside a colon and a letter.
const SYNTAX = [GFM, cjkFriendly, remarkPlain];
const PARSER = unified().use(remarkParse).use(SYNTAX);
const PLAIN = [...SYNTAX, remarkImages];
const CITED = [...PLAIN, remarkCitations];

interface Props {
  text: string;
  /** null: not checked yet. Left out: the text has no citations. */
  citations?: Citation[] | null;
}

export const Markdown = memo(function Markdown({ text, citations }: Props) {
  const plain = <div className="plain">{text}</div>;
  if (text.length > MAX_CHARS) return plain;
  return (
    <CitationContext value={citations ?? null}>
      {/* Text that is nested thousands of levels deep breaks the parser, not the page. */}
      <Fallback text={text} to={plain}>
        <div className="markdown">
          <Content text={text} plugins={citations === undefined ? PLAIN : CITED} />
        </div>
      </Fallback>
    </CitationContext>
  );
});

function Content({ text, plugins }: { text: string; plugins: typeof PLAIN }) {
  return (
    <ReactMarkdown
      remarkPlugins={plugins}
      components={components}
      urlTransform={(url) => safeUrl(url)}
    >
      {closeAddresses(text)}
    </ReactMarkdown>
  );
}

interface FallbackProps {
  text: string;
  to: ReactNode;
  children: ReactNode;
}

class Fallback extends Component<FallbackProps, { failed: boolean; text: string }> {
  state = { failed: false, text: this.props.text };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  static getDerivedStateFromProps({ text }: FallbackProps, state: { text: string }) {
    return text === state.text ? null : { failed: false, text };
  }

  render() {
    return this.state.failed ? this.props.to : this.props.children;
  }
}
