import { describe, expect, it } from "vitest";

import { providerPresets } from "./claudeProviderPresets";
import { claudeDesktopProviderPresets } from "./claudeDesktopProviderPresets";
import { codexProviderPresets } from "./codexProviderPresets";
import { geminiProviderPresets } from "./geminiProviderPresets";

describe("SAP AI Core provider presets", () => {
  it("registers exactly one SAP AI Core preset on every supported surface", () => {
    for (const list of [
      providerPresets,
      claudeDesktopProviderPresets,
      codexProviderPresets,
      geminiProviderPresets,
    ]) {
      expect(list.filter((p) => p.name === "SAP AI Core")).toHaveLength(1);
    }
  });

  it("Claude preset is a managed cloud_provider declaring sap_ai_core", () => {
    const preset = providerPresets.find((p) => p.name === "SAP AI Core")!;
    expect(preset.category).toBe("cloud_provider");
    expect(preset.providerType).toBe("sap_ai_core");
    // Anthropic passthrough; service key lives in meta.sapAiCore, not settingsConfig.
    expect(preset.apiFormat ?? "anthropic").toBe("anthropic");
    expect(preset.settingsConfig).toEqual({});
    // No template plumbing — the shared SapAiCoreFields panel handles entry.
    expect(preset.templateValues).toBeUndefined();
  });

  it("Codex preset is a managed cloud_provider declaring sap_ai_core", () => {
    const preset = codexProviderPresets.find((p) => p.name === "SAP AI Core")!;
    expect(preset.category).toBe("cloud_provider");
    expect(preset.providerType).toBe("sap_ai_core");
    // auth/config stay empty — real config is meta.sapAiCore.
    expect(preset.auth).toEqual({});
    expect(preset.config).toBe("");
  });

  it("Gemini/Antigravity preset is a managed cloud_provider declaring sap_ai_core", () => {
    const preset = geminiProviderPresets.find((p) => p.name === "SAP AI Core")!;
    expect(preset.category).toBe("cloud_provider");
    expect(preset.providerType).toBe("sap_ai_core");
    expect(preset.settingsConfig).toEqual({});
  });

  it("Claude Desktop preset is a proxy-mode cloud_provider declaring sap_ai_core", () => {
    const preset = claudeDesktopProviderPresets.find(
      (p) => p.name === "SAP AI Core",
    )!;
    expect(preset.category).toBe("cloud_provider");
    expect(preset.providerType).toBe("sap_ai_core");
    expect(preset.mode).toBe("proxy");
    expect(preset.apiFormat).toBe("anthropic");
    // Default 4-tier routes so Claude Desktop proxy routing works out of the box.
    expect((preset.modelRoutes ?? []).length).toBeGreaterThan(0);
  });
});
