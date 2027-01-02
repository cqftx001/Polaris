// Server-Sent Events from bytes. EventSource cannot send the Authorization header.

export interface SseEvent {
  id: string | null; // of this very event; the server leaves it out for "waiting" and "end"
  event: string;
  data: string;
}

export class SseParser {
  // Keeps the bytes of a character that a chunk has cut in two.
  private decoder = new TextDecoder();
  private buffer = "";
  private scanned = 0; // no line break before this place, so a long line is searched once
  private id: string | null = null;
  private event = "";
  private data: string[] = [];

  /** The events that this chunk completes. One without its empty line is never returned. */
  push(chunk: Uint8Array): SseEvent[] {
    this.buffer += this.decoder.decode(chunk, { stream: true });
    const found: SseEvent[] = [];
    const lineBreak = /\r\n|\r|\n/g;
    let start = 0;
    lineBreak.lastIndex = this.scanned;
    for (let match = lineBreak.exec(this.buffer); match; match = lineBreak.exec(this.buffer)) {
      // The other half of this line break may be in the next chunk.
      if (match[0] === "\r" && lineBreak.lastIndex === this.buffer.length) break;
      const event = this.line(this.buffer.slice(start, match.index));
      if (event) found.push(event);
      start = lineBreak.lastIndex;
    }
    this.buffer = this.buffer.slice(start);
    this.scanned = Math.max(0, this.buffer.length - 1);
    return found;
  }

  private line(line: string): SseEvent | null {
    if (line === "") {
      const event = { id: this.id, event: this.event || "message", data: this.data.join("\n") };
      const complete = this.data.length > 0;
      this.id = null;
      this.event = "";
      this.data = [];
      return complete ? event : null;
    }
    const colon = line.indexOf(":");
    if (colon === 0) return null; // a comment, e.g. the heartbeat
    const name = colon < 0 ? line : line.slice(0, colon);
    const value = colon < 0 ? "" : line.slice(colon + 1).replace(/^ /, "");
    if (name === "data") this.data.push(value);
    else if (name === "event") this.event = value;
    else if (name === "id") this.id = value;
    return null;
  }
}
