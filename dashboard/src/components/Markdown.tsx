import { Fragment, type ReactNode } from "react";

/** Just enough Markdown for the model's replies: headings, bulleted and numbered lists, code blocks,
 *  rules, **bold**, *italics* and `code`. It builds React elements, never HTML, so a reply can't
 *  inject markup. Syntax that isn't closed yet (mid-stream) shows as plain text until it is. */

type Block =
  | { kind: "p"; indent: number; lines: string[] }
  | { kind: "h"; text: string }
  | { kind: "li"; indent: number; marker: string; text: string }
  | { kind: "code"; lines: string[] }
  | { kind: "hr" };

function parse(text: string): Block[] {
  const blocks: Block[] = [];
  const lines = text.split("\n");
  let para: Extract<Block, { kind: "p" }> | null = null; // the paragraph still taking lines
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    let m: RegExpExecArray | null;
    if (/^\s*```/.test(line)) {
      // A code block runs to the closing fence, or to the end of the text while it streams.
      const code: string[] = [];
      while (++i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i]);
      blocks.push({ kind: "code", lines: code });
      para = null;
    } else if ((m = /^\s*#{1,6}\s+(.*)$/.exec(line))) {
      blocks.push({ kind: "h", text: m[1] });
      para = null;
    } else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) {
      blocks.push({ kind: "hr" });
      para = null;
    } else if ((m = /^(\s*)([-*+]|\d+[.)])\s+(.*)$/.exec(line))) {
      blocks.push({ kind: "li", indent: m[1].length, marker: /\d/.test(m[2]) ? m[2] : "•", text: m[3] });
      para = null;
    } else if (line.trim() === "") {
      para = null; // a blank line ends the paragraph
    } else if (para) {
      para.lines.push(line);
    } else {
      para = { kind: "p", indent: line.length - line.trimStart().length, lines: [line] };
      blocks.push(para);
    }
  }
  return blocks;
}

/** `code`, **bold** and *italics* inside one line. Code goes first, so stars inside it stay as written. */
function inline(text: string): ReactNode[] {
  return text.split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*\s](?:[^*]*[^*\s])?\*)/g).map((part, i) => {
    if (i % 2 === 0) return part; // split() puts the matches at the odd indexes
    if (part.startsWith("`")) return <code key={i}>{part.slice(1, -1)}</code>;
    if (part.startsWith("**")) return <strong key={i}>{part.slice(2, -2)}</strong>;
    return <em key={i}>{part.slice(1, -1)}</em>;
  });
}

const indented = (indent: number) => (indent ? { marginLeft: `${Math.round(indent * 4) / 10}em` } : undefined);

/** `caret` puts the streaming cursor at the end of the last block, right after the newest text. */
export function Markdown({ text, caret = false }: { text: string; caret?: boolean }) {
  const blocks = parse(text);
  const cursor = caret ? <span className="caret" /> : null;
  return (
    <>
      {blocks.map((b, i) => {
        const end = i === blocks.length - 1 ? cursor : null;
        switch (b.kind) {
          case "h":
            return <div key={i} className="md-h">{inline(b.text)}{end}</div>;
          case "hr":
            return <Fragment key={i}><hr />{end}</Fragment>;
          case "code":
            return <pre key={i}><code>{b.lines.join("\n")}</code>{end}</pre>;
          case "li":
            return (
              <div key={i} className="md-li" style={indented(b.indent)}>
                <span className="md-marker">{b.marker}</span>
                <span>{inline(b.text)}{end}</span>
              </div>
            );
          case "p":
            return (
              <p key={i} style={indented(b.indent)}>
                {b.lines.map((l, j) => <Fragment key={j}>{j > 0 && <br />}{inline(l.trim())}</Fragment>)}
                {end}
              </p>
            );
        }
      })}
      {blocks.length === 0 && cursor}
    </>
  );
}
