import { expect, test } from "vitest";
import { type SseEvent, SseParser } from "./sse";

const STREAM =
  ': connected\n\nid: 1\nevent: text_delta\ndata: {"text":"事务🙂隔离"}\n\n' +
  ": heartbeat\n\nid: 2\r\nevent: a\r\ndata: x\r\ndata:  y\r\n\r\n" +
  'event: waiting\ndata: {"action":"approve"}\n\nevent: end\rdata: {}\r\r';

const EXPECTED: SseEvent[] = [
  { id: "1", event: "text_delta", data: '{"text":"事务🙂隔离"}' },
  { id: "2", event: "a", data: "x\n y" },
  { id: null, event: "waiting", data: '{"action":"approve"}' },
  { id: null, event: "end", data: "{}" },
];

function parse(...chunks: Uint8Array[]): SseEvent[] {
  const parser = new SseParser();
  return chunks.flatMap((chunk) => parser.push(chunk));
}

// The last line break is a CR, which may be half of a CRLF.
const bytes = new TextEncoder().encode(`${STREAM}: more\n`);

test("a stream in one piece", () => {
  expect(parse(bytes)).toEqual(EXPECTED);
});

test("cut in two at every byte, also within a character and a line break", () => {
  for (let at = 0; at <= bytes.length; at++) {
    expect(parse(bytes.slice(0, at), bytes.slice(at)), `cut at ${at}`).toEqual(EXPECTED);
  }
});

test("one byte at a time", () => {
  expect(parse(...Array.from(bytes, (byte) => Uint8Array.of(byte)))).toEqual(EXPECTED);
});

test("an event that is not complete does not count", () => {
  const encoder = new TextEncoder();
  expect(parse(encoder.encode("id: 3\nevent: a\ndata: x\n"))).toEqual([]);
  expect(parse(encoder.encode("id: 3\nevent: a\n\n"))).toEqual([]);
});
