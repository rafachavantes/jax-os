import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./fonts.css";
import "../app/globals.css";
import App from "./App";

const container = document.getElementById("root");
if (!container) throw new Error("#root element missing");

createRoot(container).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
