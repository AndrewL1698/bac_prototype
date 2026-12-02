import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The app serves this build at /, /new and /m/<id> (montage/app/gradio_app.py react_app). Gradio already owns
// /assets, so the built files go under /ui. In development (npm run dev) the API, sign-in and files come from the
// app started by scripts/dev_ui.py. changeOrigin stays off: Gradio builds the client's API URLs from the Host header,
// and they must point back here (same origin as the sign-in cookie), not at :7860.
// MONTAGE_API points the proxy at another app (e.g. a second scripts/dev_ui.py --port 7861).
const app = { target: process.env.MONTAGE_API ?? "http://127.0.0.1:7860", changeOrigin: false };
export default defineConfig({
  plugins: [react()],
  build: { assetsDir: "ui" },
  server: { proxy: Object.fromEntries(["/config", "/gradio_api", "/login", "/logout"].map((p) => [p, app])) },
});
