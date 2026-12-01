/// <reference types="vitest" />
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Practical examples (repo/practical/) ship their own engine code, e.g. the race car's
// physics and trainer. The web app imports that code as-is through "@practical/...",
// so the browser runs exactly what `npm run train` runs in the terminal.
const practical = fileURLToPath(new URL("../../practical", import.meta.url));

// In development the API runs separately (uvicorn on :8000); Vite forwards /api to it.
export default defineConfig({
  plugins: [react()],
  resolve: { alias: { "@practical": practical } },
  worker: { format: "es" },
  server: {
    port: 5173,
    proxy: { "/api": process.env.API_URL ?? "http://localhost:8000" },
    fs: { allow: [".", practical] },
  },
  test: { environment: "node" },
});
