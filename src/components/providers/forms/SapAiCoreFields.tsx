import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { FormLabel } from "@/components/ui/form";
import { ImeSafeInput } from "@/components/ui/ime-safe-input";
import { Textarea } from "@/components/ui/textarea";
import { toast } from "@/lib/toast";
import { fetchSapAiCoreModels } from "@/lib/api/model-fetch";

/** SAP AI Core upstream config, stored in `meta.sapAiCore` (decoupled from the
 * per-app config editor). Shared by the Claude and Codex add-provider forms. */
export interface SapAiCoreConfig {
  clientId?: string;
  clientSecret?: string;
  tokenUrl?: string;
  apiBaseUrl?: string;
  resourceGroup?: string;
}

/** Read a dot-path (e.g. "serviceurls.AI_API_URL") out of a parsed object. */
function readJsonPath(obj: unknown, path: string): string | undefined {
  let cur: unknown = obj;
  for (const key of path.split(".")) {
    if (cur == null || typeof cur !== "object") return undefined;
    cur = (cur as Record<string, unknown>)[key];
  }
  if (cur == null) return undefined;
  return typeof cur === "string" ? cur : String(cur);
}

const FIELDS: Array<{
  key: keyof SapAiCoreConfig;
  label: string;
  placeholder: string;
  required: boolean;
}> = [
  {
    key: "clientId",
    label: "Client ID (clientid)",
    placeholder: "sb-...!b...|aicore!b...",
    required: true,
  },
  {
    key: "clientSecret",
    label: "Client Secret (clientsecret)",
    placeholder: "service key clientsecret",
    required: true,
  },
  {
    key: "tokenUrl",
    label: "OAuth Token URL (url)",
    placeholder: "https://<tenant>.authentication.<region>.hana.ondemand.com",
    required: true,
  },
  {
    key: "apiBaseUrl",
    label: "AI API URL (serviceurls.AI_API_URL)",
    placeholder: "https://api.ai.<region>.aws.ml.hana.ondemand.com",
    required: true,
  },
  {
    key: "resourceGroup",
    label: "Resource Group",
    placeholder: "default",
    required: false,
  },
];

/** Dot-paths in a pasted SAP service key JSON for each config field. */
const IMPORT_PATHS: Partial<Record<keyof SapAiCoreConfig, string[]>> = {
  clientId: ["clientid"],
  clientSecret: ["clientsecret"],
  tokenUrl: ["url"],
  apiBaseUrl: ["serviceurls.AI_API_URL"],
};

/**
 * Shared SAP AI Core service-key panel. Lets the user paste a service key JSON
 * (auto-fills the fields), edit them, and test the key by discovering models.
 * The same panel serves every coding agent that targets SAP AI Core.
 */
export function SapAiCoreFields({
  value,
  onChange,
}: {
  value: SapAiCoreConfig;
  onChange: (next: SapAiCoreConfig) => void;
}) {
  const { t } = useTranslation();
  const [rawJson, setRawJson] = useState("");
  const [importStatus, setImportStatus] = useState<{
    ok: boolean;
    msg: string;
  } | null>(null);
  const [isTesting, setIsTesting] = useState(false);

  const setField = (key: keyof SapAiCoreConfig, next: string) => {
    onChange({ ...value, [key]: next });
  };

  const handleImport = (text: string) => {
    setRawJson(text);
    const trimmed = text.trim();
    if (!trimmed) {
      setImportStatus(null);
      return;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      setImportStatus({
        ok: false,
        msg: t("providerForm.sapImportParseError", {
          defaultValue: "JSON 解析失败，请检查粘贴内容",
        }),
      });
      return;
    }
    const next: SapAiCoreConfig = { ...value };
    let filled = 0;
    for (const [key, paths] of Object.entries(IMPORT_PATHS)) {
      for (const path of paths ?? []) {
        const v = readJsonPath(parsed, path);
        if (v) {
          next[key as keyof SapAiCoreConfig] = v;
          filled += 1;
          break;
        }
      }
    }
    onChange(next);
    setImportStatus(
      filled > 0
        ? {
            ok: true,
            msg: t("providerForm.sapImportFilled", {
              count: filled,
              defaultValue: `已自动填充 ${filled} 个字段`,
            }),
          }
        : {
            ok: false,
            msg: t("providerForm.sapImportNoFields", {
              defaultValue: "未从 JSON 中找到可填充的字段",
            }),
          },
    );
  };

  const handleTest = () => {
    setIsTesting(true);
    fetchSapAiCoreModels({
      clientId: value.clientId ?? "",
      clientSecret: value.clientSecret ?? "",
      tokenUrl: value.tokenUrl ?? "",
      apiBaseUrl: value.apiBaseUrl ?? "",
      resourceGroup: value.resourceGroup,
    })
      .then((models) => {
        if (models.length === 0) {
          toast.info(
            t("providerForm.sapTestEmpty", {
              defaultValue: "连接成功，但未发现运行中的模型部署",
            }),
          );
          return;
        }
        const names = models
          .map((m) => m.id)
          .slice(0, 8)
          .join(", ");
        toast.success(
          t("providerForm.sapTestSuccess", {
            count: models.length,
            names,
            defaultValue: `连接成功，发现 ${models.length} 个模型：${names}`,
          }),
        );
      })
      .catch((err) => {
        const msg = String(err);
        toast.error(
          t("providerForm.sapTestFailed", {
            defaultValue: `连接失败：${msg}`,
            msg,
          }),
        );
      })
      .finally(() => setIsTesting(false));
  };

  const canTest = Boolean(
    value.clientId && value.clientSecret && value.tokenUrl && value.apiBaseUrl,
  );

  return (
    <div className="space-y-4">
      {/* Service Key JSON 一键导入 */}
      <div className="space-y-2">
        <FormLabel htmlFor="sap-json-import">
          {t("providerForm.sapImportLabel", {
            defaultValue: "Service Key JSON",
          })}
        </FormLabel>
        <Textarea
          id="sap-json-import"
          rows={5}
          value={rawJson}
          onChange={(e) => handleImport(e.target.value)}
          placeholder={
            '{\n  "clientid": "...",\n  "clientsecret": "...",\n  "url": "https://...authentication...hana.ondemand.com",\n  "serviceurls": { "AI_API_URL": "https://api.ai..." }\n}'
          }
          className="font-mono text-xs"
          autoComplete="off"
          spellCheck={false}
        />
        <p className="text-xs text-muted-foreground">
          {t("providerForm.sapImportHint", {
            defaultValue:
              "粘贴 BTP → AI Core 实例的 Service Key JSON，自动填充下方字段（Resource Group 除外）",
          })}
        </p>
        {importStatus && (
          <p
            className={
              importStatus.ok
                ? "text-xs text-emerald-600 dark:text-emerald-400"
                : "text-xs text-red-600 dark:text-red-400"
            }
          >
            {importStatus.msg}
          </p>
        )}
      </div>

      {/* 字段 */}
      <div className="space-y-4">
        {FIELDS.map((field) => (
          <div key={field.key} className="space-y-2">
            <FormLabel htmlFor={`sap-${field.key}`}>{field.label}</FormLabel>
            <ImeSafeInput
              id={`sap-${field.key}`}
              type={field.key === "clientSecret" ? "password" : "text"}
              value={value[field.key] ?? ""}
              onValueChange={(next) => setField(field.key, next)}
              placeholder={field.placeholder}
              autoComplete="off"
            />
          </div>
        ))}
      </div>

      {/* 测试连接 / 发现模型 */}
      <div className="flex items-center gap-3">
        <Button
          type="button"
          variant="outline"
          disabled={!canTest || isTesting}
          onClick={handleTest}
        >
          {isTesting
            ? t("providerForm.sapTesting", { defaultValue: "测试中…" })
            : t("providerForm.sapTest", {
                defaultValue: "测试连接 / 获取模型",
              })}
        </Button>
        <span className="text-xs text-muted-foreground">
          {t("providerForm.sapTestHint", {
            defaultValue: "用服务密钥调用 AI Core 验证并列出可用模型",
          })}
        </span>
      </div>
    </div>
  );
}
