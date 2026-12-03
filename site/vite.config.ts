import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const releaseDir = path.resolve(import.meta.dirname, "../publication/releases/latest");

export default defineConfig({
  base: process.env.VITE_BASE ?? "./",
  publicDir: releaseDir,
  plugins: [react(), tailwindcss()],
  build: {
    outDir: "dist",
    emptyOutDir: true,
  },
});
