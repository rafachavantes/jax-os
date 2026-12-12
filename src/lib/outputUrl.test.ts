import { describe, expect, it } from "vitest";
import { outputApiUrl, outputUrl } from "./outputUrl";

describe("outputUrl & outputApiUrl", () => {
  it("serializes project and run into SPA and API URLs", () => {
    expect(outputUrl({ project: "jax-os", run: "a1b2c3d4e5f6" })).toBe(
      "/executions/output?project=jax-os&run=a1b2c3d4e5f6",
    );
    expect(outputApiUrl({ project: "jax-os", run: "a1b2c3d4e5f6" })).toBe(
      "/api/executions/output?project=jax-os&run=a1b2c3d4e5f6",
    );
  });

  it("preserves leading and trailing ASCII spaces in project verbatim without trimming", () => {
    expect(outputUrl({ project: " my-repo ", run: "a1b2c3d4e5f6" })).toBe(
      "/executions/output?project=+my-repo+&run=a1b2c3d4e5f6",
    );
    expect(outputApiUrl({ project: " my-repo ", run: "a1b2c3d4e5f6" })).toBe(
      "/api/executions/output?project=+my-repo+&run=a1b2c3d4e5f6",
    );
  });

  it("omits empty project or run cleanly", () => {
    expect(outputUrl({ project: "", run: "" })).toBe("/executions/output");
    expect(outputApiUrl({ project: "", run: "" })).toBe("/api/executions/output");
  });
});
