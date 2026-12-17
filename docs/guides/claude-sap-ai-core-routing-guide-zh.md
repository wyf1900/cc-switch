# 在各 coding agent 中通过 CC Switch 使用 SAP AI Core

> 适用于 CC Switch 4.0.57 及以后版本。依据仓库代码与文档整理，示例数据均已脱敏。

CC Switch 可以把四个 coding-agent 入口路由到 **SAP AI Core**（它用一个企业网关托管 Claude、GPT、Gemini）：

| CC Switch 入口 | SAP 模型族 | 原生上游端点 |
| --- | --- | --- |
| **Claude Code** | Claude | Bedrock `.../deployments/{id}/invoke`（流式 `/invoke-with-response-stream`） |
| **Claude Desktop** | Claude | 同上（共用 Claude 适配器） |
| **Codex** | GPT | Responses `.../deployments/{id}/responses` |
| **Antigravity**（及 Gemini CLI） | Gemini | Vertex `.../deployments/{id}/models/{model}:generateContent` |

## 为什么需要本地路由

SAP AI Core **不**直接暴露各家原生 API：它用 XSUAA 服务密钥走 OAuth2 **client-credentials** 鉴权（`clientid`/`clientsecret` 换短期 bearer token），每个模型对应一个 **deployment**，且每个请求都要带 `AI-Resource-Group` 头。coding agent 直连会失败：它不会换 token、不知道 deployment 地址、也不会补资源组头。

CC Switch 让每个 agent 连自己的**本地路由**、照常说自己的原生协议。当前供应商是 SAP AI Core 时，路由会：

1. 用服务密钥换 bearer token（缓存并自动刷新）。
2. 调 `GET /v2/lm/deployments` 自动发现 deployment，按请求模型（或唯一运行中的 deployment）选中一个——**你无需填 deployment ID**。
3. 按模型族把请求改写到该 deployment 的原生端点（见上表）。
4. 注入 `Authorization: Bearer` 和 `AI-Resource-Group`。
5. 按模型族做必要的 SAP 兼容整形：
   - **Claude**：整形成 SAP 的 Bedrock-Anthropic schema（加 `anthropic_version`；去掉 `model`、`stream`、`context_management`；剥 `cache_control.scope`；`thinking` 转成 `adaptive` + `output_config.effort`；`tool_use.input` 归一化；把白名单内的 `anthropic-beta` 头搬进 body）。
   - **Codex（Responses）**：剥离多轮回传的 `reasoning.encrypted_content`（避免 SAP Azure 404）；将 `type: "custom"` 工具（如 `apply_patch`）及历史 `custom_tool_call`/`output` 双向桥接为 `function` 并剥离 Azure 不支持的托管工具类型；流式响应自动补齐 SAP 省略的 SSE `event:` 头并将流式/非流式调用还原为原生 `custom_tool_call`。
   - **Antigravity / Gemini**：剥离 SAP 拒收的 `functionResponse.id`；将 `thinkingBudget: 0` 改写为 `-1`（动态）；把 `tools`/`generationConfig` 里 proto3 字符串化的整数 JSON Schema 约束（如 `"minLength": "1"`）转回数字。

响应保持各 agent 的原生结构（SAP 对 Claude 返回 Anthropic 原生 SSE，Codex 返回补齐 `event:` 头与自定义工具解包后的 OpenAI Responses SSE，Antigravity 返回 Gemini 原生 SSE）。

## 前置条件

- 已安装 CC Switch，目标 agent 已安装并至少运行过一次。
- 一个带 **SAP AI Core** 实例的 SAP BTP 子账户，以及它的 **service key**。密钥 JSON 含 `clientid`、`clientsecret`、`url`（XSUAA token 服务器）、`serviceurls.AI_API_URL`。
- AI Core 里至少有一个对应模型族的**运行中 deployment**。你**不需要**知道它的 deployment ID。

## 添加供应商（四个入口流程一致）

1. 打开 CC Switch，切到目标标签（**Claude Code**、**Claude Desktop**、**Codex** 或 **Antigravity**）。
2. 点加号，选 **SAP AI Core** 预设。
3. 在 **Service Key JSON** 框里粘贴整个服务密钥 JSON——CC Switch 自动填 **Client ID**、**Client Secret**、**OAuth Token URL**、**AI API URL**。（也可手填：`clientid`、`clientsecret`、`url`、`serviceurls.AI_API_URL`。）
4. 填 **Resource Group**（通常 `default`）。
5. 点 **测试连接 / 获取模型** 验证密钥并列出已部署模型。
6. 保存，然后把 agent 切到该供应商。

服务密钥只存在 CC Switch 内部（供应商的 `meta.sapAiCore`），**绝不写进 agent 自己的配置文件**——那里只写本地路由地址 + 占位凭据。

### deployment 怎么选

CC Switch 调 `GET /v2/lm/deployments`（带短缓存）挑一个**运行中**的 deployment：

- 该族只有一个 → 始终用它。
- 多个 → 用模型名和 agent 发出的 model 匹配（忽略顺序/分隔符，`claude-sonnet-4` 能对上 SAP 的 `anthropic--claude-4-sonnet`）。
- 匹配不上 → 请求报错并列出可用模型名。

## 各入口说明

- **Claude Desktop** 用它的代理（本地路由）模式；预设默认把 Sonnet/Opus/Haiku 四档映射到 Claude 型号。只有一个 Claude deployment 时都回退到它。
- **Antigravity / Gemini CLI**：模型从请求 URL 路径取；同一个预设两者通用。
- **Codex** 把原生 Responses 转发到 SAP 的 `/responses`，不做 Responses↔Chat 转换。

## 验证

在 agent 里跑一次对话。CC Switch 代理日志里应能看到请求目标被改写成 `.../v2/inference/deployments/<id>/...`、带 `AI-Resource-Group` 头、返回 `200`。`401` 说明换 token 失败（查 client id/secret 和 token URL）；`400`/`404` 通常是 AI API URL 或资源组填错，或该族没有匹配的 deployment。

## 限制

- **仅对已知 SAP 兼容差异做最小整形**：各模型族仍走原生端点并保留绝大部分原生字段与 Prompt Cache 能力；若你的租户 deployment 有新差异，带样例提 issue 即可按模型族隔离扩展。
- **编辑已有供应商**会重新打开同一个服务密钥面板；换密钥时改字段（或重贴 JSON）再保存即可。
