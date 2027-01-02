import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

export default defineConfig({
  plugins: [react()],
  build: {
    // The page's security policy allows files of this server only, so nothing goes into data: URLs.
    assetsInlineLimit: 0,
  },
  server: {
    // `npm run dev` in web/, next to `make run`.
    proxy: { "/v1": "http://127.0.0.1:8000" },
  },
  test: {
    environment: "jsdom",
    include: ["src/**/*.test.{ts,tsx}"],
    setupFiles: ["src/setup.test-env.ts"],
  },
});
