import { defineConfig } from "vite";

// base './' makes every URL relative, so dist/ works from any path
// (a subfolder of a Next.js public/ dir, an iframe, file hosting).
export default defineConfig({
  base: "./",
  build: { outDir: "dist", assetsInlineLimit: 0, chunkSizeWarningLimit: 900 },
});
