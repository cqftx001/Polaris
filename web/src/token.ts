// Where the access token is kept: until the tab is closed, or on this computer if the user says so.

const NAME = "polaris.token";

export const readToken = (): string | null =>
  sessionStorage.getItem(NAME) ?? localStorage.getItem(NAME);

export function storeToken(token: string, remember: boolean): void {
  forgetToken();
  (remember ? localStorage : sessionStorage).setItem(NAME, token);
}

export function forgetToken(): void {
  sessionStorage.removeItem(NAME);
  localStorage.removeItem(NAME);
}
