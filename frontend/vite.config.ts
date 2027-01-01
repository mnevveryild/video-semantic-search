import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react()],
  server: {
    // Tarayıcı tek adres görür, /api istekleri FastAPI'ye iletilir.
    proxy: { "/api": "http://127.0.0.1:8000" },
  },
});
