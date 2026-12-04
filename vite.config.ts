import path from "node:path";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: process.env.JAXOS_API_URL || "http://127.0.0.1:3101",
        changeOrigin: false,
      },
    },
  },
  publicDir: "public",
  build: { outDir: "web/dist", emptyOutDir: true },
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "src"),
      "next/link": path.resolve(__dirname, "src/spa/compat/next-link.tsx"),
      "next/navigation": path.resolve(__dirname, "src/spa/compat/next-navigation.ts"),
      "next/dynamic": path.resolve(__dirname, "src/spa/compat/next-dynamic.tsx"),
    },
  },
});
