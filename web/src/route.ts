import { useSyncExternalStore } from "react";

// In the hash, so that the server never sees it and a reload stays where it was.
export type Route =
  | { view: "chat"; id: string | null }
  | { view: "facts" }
  | { view: "notes" }
  | { view: "documents" }
  | { view: "skills" }
  // `document`: the one to start with.
  | { view: "study"; id: string | null; document: string | null };

const ID = "([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})";
const SESSION = new RegExp(`^#/s/${ID}$`);
const STUDY = new RegExp(`^#/study/(new/)?${ID}$`);

export function parseRoute(hash: string): Route {
  if (hash === "#/memory") return { view: "facts" };
  if (hash === "#/memory/notes") return { view: "notes" };
  if (hash === "#/documents") return { view: "documents" };
  if (hash === "#/skills") return { view: "skills" };
  if (hash.startsWith("#/study")) {
    const [, start, id = null] = STUDY.exec(hash) ?? [];
    return { view: "study", id: start ? null : id, document: start ? id : null };
  }
  // Only a real id gets into a request.
  return { view: "chat", id: SESSION.exec(hash)?.[1] ?? null };
}

export const NEW_CHAT = "#/";
export const hashOf = (session: string) => `#/s/${session}`;
export const STUDY_PAGE = "#/study";
export const studyHash = (id: string) => `${STUDY_PAGE}/${id}`;
/** Where that document is chosen already. Nothing starts by itself. */
export const newStudyHash = (document: string) => `${STUDY_PAGE}/new/${document}`;

function subscribe(listener: () => void) {
  addEventListener("hashchange", listener);
  return () => removeEventListener("hashchange", listener);
}

export const useHash = () => useSyncExternalStore(subscribe, () => location.hash);

/** At once, not after the current event like a change of location.hash. */
export function go(hash: string, replace = false): void {
  if (hash === location.hash) return;
  history[replace ? "replaceState" : "pushState"](null, "", hash);
  dispatchEvent(new HashChangeEvent("hashchange"));
}
