// Worker entry: keeps the standard `new URL("./path", import.meta.url)` pattern
// bundler-resolvable (Vite rejects bare package specifiers there).
import "monaco-editor/editor/editor.worker.js";
