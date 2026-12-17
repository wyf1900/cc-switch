//! SAP AI Core OpenAI Responses API request/response shaping for Codex.
//!
//! SAP AI Core serves OpenAI models through Azure OpenAI Service, which has
//! three native Responses API quirks compared to OpenAI's public API:
//!
//! 1. **Re-submitted `reasoning.encrypted_content` 404s** — Codex runs
//!    statelessly (`store: false` + `include: ["reasoning.encrypted_content"]`)
//!    and threads prior `reasoning` items (with `id: "rs_..."` and
//!    `encrypted_content`) back into subsequent turns. Azure OpenAI rejects the
//!    re-submitted `encrypted_content` with `404 Resource not found`, while
//!    still requiring the `reasoning` item's `id` to stay for tool-call pairing.
//!    We strip only `encrypted_content` from `input` items of `type: "reasoning"`.
//!
//! 2. **Tool-type allowlist (`custom` / `apply_patch` rejected with 400)** —
//!    Azure OpenAI only accepts `type: "function"` tools and rejects Codex's
//!    freeform `type: "custom"` (`apply_patch`), `web_search`, `tool_search`,
//!    etc. We bidirectionally bridge `type: "custom"` tools (along with matching
//!    `tool_choice` and multi-turn `custom_tool_call` / `custom_tool_call_output`
//!    input items) to standard `type: "function"` tools with a single required
//!    `"content"` string parameter, and unwrap both streaming and non-streaming
//!    responses back to `custom_tool_call` / `response.custom_tool_call_input.*`
//!    events. Other unsupported tool types are stripped.
//!
//! 3. **Missing SSE `event:` headers** — SAP AI Core's Responses stream omits
//!    the `event: <type>` line and emits only `data: {"type": "..."}`. Strict
//!    SSE consumers dispatch by event name, so we synthesize `event: <type>`
//!    when absent while keeping unchanged `data:` payloads byte-for-byte intact.

use std::collections::{HashMap, HashSet};

use bytes::Bytes;
use futures::stream::{Stream, StreamExt};
use serde_json::{json, Map, Value};

use crate::proxy::sse::{strip_sse_field, SseBuffer};

/// Single string parameter name used when bridging Responses `type: "custom"`
/// tools (e.g. Codex CLI's `apply_patch`) to standard `type: "function"` tools.
const CUSTOM_TOOL_CONTENT_PARAM: &str = "content";

/// Guard JSON unmarshaling of huge tool payloads.
const MAX_CUSTOM_TOOL_ARGUMENTS_LEN: usize = 1_000_000;

/// Per-request bidirectional custom-tool bridge state captured during request
/// shaping and consumed when rewriting the matching upstream response.
#[derive(Debug, Default, Clone)]
pub struct SapResponsesBridgeState {
    /// Maps custom tool name → original `type: "custom"` tool definition.
    custom_tools: HashMap<String, Value>,
    /// Original `tool_choice` value when rewritten for bridged custom tools.
    original_tool_choice: Option<Value>,
    tool_choice_bridged: bool,
}

impl SapResponsesBridgeState {
    pub fn has_custom_tools(&self) -> bool {
        !self.custom_tools.is_empty()
    }

    fn is_custom_tool(&self, name: &str) -> bool {
        !name.is_empty() && self.custom_tools.contains_key(name)
    }
}

/// Adapt an OpenAI Responses API request body for SAP AI Core's Azure OpenAI
/// deployment in place, returning the per-request custom-tool bridge state.
pub fn shape_sap_responses_body(body: &mut Value) -> SapResponsesBridgeState {
    let mut state = SapResponsesBridgeState::default();
    let Some(obj) = body.as_object_mut() else {
        return state;
    };

    strip_reasoning_encrypted_content(obj);

    let mut custom_tools: HashMap<String, Value> = HashMap::new();
    let mut has_remaining_tools = false;

    if let Some(items) = obj.get("tools").and_then(Value::as_array) {
        let mut filtered = Vec::with_capacity(items.len());
        for item in items {
            let Some(tool_obj) = item.as_object() else {
                // Unexpected non-object entry — pass through untouched.
                filtered.push(item.clone());
                continue;
            };
            let tool_type = tool_obj.get("type").and_then(Value::as_str).unwrap_or("");
            if tool_type == "custom" {
                if let Some((name, fn_tool)) = convert_custom_tool_to_function_tool(tool_obj) {
                    custom_tools.insert(name, item.clone());
                    filtered.push(fn_tool);
                }
                continue;
            }
            // Allowlist: keep `function` and legacy entries with no/empty `type`;
            // strip unsupported hosted/private tool types (`web_search`, `tool_search`, …).
            if !tool_type.is_empty() && tool_type != "function" {
                continue;
            }
            filtered.push(item.clone());
        }

        if filtered.is_empty() {
            obj.remove("tools");
        } else {
            has_remaining_tools = true;
            obj.insert("tools".to_string(), Value::Array(filtered));
        }
    }

    bridge_or_clean_tool_choice(obj, &custom_tools, has_remaining_tools, &mut state);

    if !custom_tools.is_empty() {
        bridge_custom_tool_input_items(obj, &custom_tools);
        state.custom_tools = custom_tools;
    }

    state
}

/// Remove `encrypted_content` from every `type: "reasoning"` item in `input`,
/// preserving the item and its `id` (`rs_...`) for tool-call pairing.
fn strip_reasoning_encrypted_content(obj: &mut Map<String, Value>) {
    let Some(items) = obj.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };
    for item in items.iter_mut() {
        let Some(item_obj) = item.as_object_mut() else {
            continue;
        };
        if item_obj.get("type").and_then(Value::as_str) == Some("reasoning") {
            item_obj.remove("encrypted_content");
        }
    }
}

/// Convert `{"type": "custom", "name": "...", ...}` into a Responses API
/// `{"type": "function", ...}` tool with a single required `"content"` string
/// parameter so Azure OpenAI accepts it.
fn convert_custom_tool_to_function_tool(tool: &Map<String, Value>) -> Option<(String, Value)> {
    if tool.get("type").and_then(Value::as_str) != Some("custom") {
        return None;
    }
    let name = tool
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())?;

    let raw_desc = tool
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("");
    let suffix = custom_tool_grammar_suffix(tool.get("format"));
    let description = match (!raw_desc.is_empty(), !suffix.is_empty()) {
        (true, true) => format!("{raw_desc}\n\n{suffix}"),
        (false, true) => suffix,
        _ => raw_desc.to_string(),
    };

    let fn_tool = json!({
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {
                CUSTOM_TOOL_CONTENT_PARAM: {
                    "type": "string",
                    "description": format!("The {name} content following the specified format"),
                }
            },
            "required": [CUSTOM_TOOL_CONTENT_PARAM],
            "additionalProperties": false,
        },
        "strict": true,
    });
    Some((name.to_string(), fn_tool))
}

fn custom_tool_grammar_suffix(format: Option<&Value>) -> String {
    let Some(format_obj) = format.and_then(Value::as_object) else {
        return String::new();
    };
    let definition = format_obj
        .get("definition")
        .and_then(Value::as_str)
        .unwrap_or("");
    if definition.is_empty() {
        return String::new();
    }
    let syntax = format_obj
        .get("syntax")
        .and_then(Value::as_str)
        .unwrap_or("");
    format!("Format:\n```{syntax}\n{definition}\n```")
}

/// Rewrite `tool_choice` entries referencing bridged custom tools to `function`
/// and drop object `tool_choice` values referencing stripped unsupported tools.
fn bridge_or_clean_tool_choice(
    obj: &mut Map<String, Value>,
    custom_tools: &HashMap<String, Value>,
    has_remaining_tools: bool,
    state: &mut SapResponsesBridgeState,
) {
    let Some(tool_choice) = obj.get("tool_choice").cloned() else {
        return;
    };
    let Some(choice_obj) = tool_choice.as_object() else {
        // String choices ("auto" / "none" / "required") stay as-is unless all
        // tools were stripped and choice is "required".
        if !has_remaining_tools && tool_choice.as_str() == Some("required") {
            obj.remove("tool_choice");
        }
        return;
    };

    if !has_remaining_tools {
        obj.remove("tool_choice");
        return;
    }

    let choice_type = choice_obj.get("type").and_then(Value::as_str).unwrap_or("");
    match choice_type {
        "custom" => {
            let name = choice_obj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .or_else(|| {
                    choice_obj
                        .get("custom")
                        .and_then(|v| v.get("name"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                });
            if let Some(name) = name
                .filter(|n| custom_tools.contains_key(*n))
                .map(str::to_string)
            {
                state.original_tool_choice = Some(tool_choice);
                state.tool_choice_bridged = true;
                obj.insert(
                    "tool_choice".to_string(),
                    json!({ "type": "function", "name": name }),
                );
            } else {
                obj.remove("tool_choice");
            }
        }
        "allowed_tools" => {
            let Some(raw_tools) = choice_obj.get("tools").and_then(Value::as_array) else {
                return;
            };
            let mut changed = false;
            let mut rewritten = Vec::with_capacity(raw_tools.len());
            for entry in raw_tools {
                let Some(em) = entry.as_object() else {
                    rewritten.push(entry.clone());
                    continue;
                };
                let et = em.get("type").and_then(Value::as_str).unwrap_or("");
                if et == "custom" {
                    let name = em.get("name").and_then(Value::as_str).unwrap_or("");
                    if custom_tools.contains_key(name) {
                        rewritten.push(json!({ "type": "function", "name": name }));
                        changed = true;
                    } else {
                        changed = true;
                    }
                } else if et.is_empty() || et == "function" {
                    rewritten.push(entry.clone());
                } else {
                    // Unsupported tool type stripped from allowed_tools.
                    changed = true;
                }
            }
            if changed {
                state.original_tool_choice = Some(tool_choice.clone());
                state.tool_choice_bridged = true;
                if rewritten.is_empty() {
                    obj.remove("tool_choice");
                } else {
                    let mut cloned = choice_obj.clone();
                    cloned.insert("tools".to_string(), Value::Array(rewritten));
                    obj.insert("tool_choice".to_string(), Value::Object(cloned));
                }
            }
        }
        "" | "function" => {}
        _ => {
            // Unsupported hosted tool choice (e.g. `web_search`) — drop it.
            obj.remove("tool_choice");
        }
    }
}

/// Rewrite multi-turn `custom_tool_call` / `custom_tool_call_output` history
/// items into `function_call` / `function_call_output` for bridged tools.
fn bridge_custom_tool_input_items(
    obj: &mut Map<String, Value>,
    custom_tools: &HashMap<String, Value>,
) {
    let Some(items) = obj.get_mut("input").and_then(Value::as_array_mut) else {
        return;
    };

    // Pass 1: rewrite custom_tool_call items and collect their call_ids.
    let mut bridged_call_ids: HashSet<String> = HashSet::new();
    for item in items.iter_mut() {
        let Some(m) = item.as_object_mut() else {
            continue;
        };
        if m.get("type").and_then(Value::as_str) != Some("custom_tool_call") {
            continue;
        }
        let Some(name) = m.get("name").and_then(Value::as_str) else {
            continue;
        };
        if !custom_tools.contains_key(name) {
            continue;
        }

        m.insert("type".to_string(), json!("function_call"));
        if let Some(id) = m
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
        {
            m.insert(
                "id".to_string(),
                json!(custom_tool_call_id_to_function_call_id(&id)),
            );
        }

        let has_arguments = m
            .get("arguments")
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
        if !has_arguments {
            let raw_input = match m.get("input") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Null) | None => String::new(),
                Some(other) => other.to_string(),
            };
            if let Ok(encoded) = serde_json::to_string(&json!({
                CUSTOM_TOOL_CONTENT_PARAM: raw_input
            })) {
                m.insert("arguments".to_string(), Value::String(encoded));
            }
        }
        m.remove("input");

        if let Some(call_id) = m
            .get("call_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            bridged_call_ids.insert(call_id.to_string());
        }
    }

    if bridged_call_ids.is_empty() {
        return;
    }

    // Pass 2: rewrite paired custom_tool_call_output items.
    for item in items.iter_mut() {
        let Some(m) = item.as_object_mut() else {
            continue;
        };
        if m.get("type").and_then(Value::as_str) != Some("custom_tool_call_output") {
            continue;
        }
        let call_id = m.get("call_id").and_then(Value::as_str).unwrap_or("");
        if !bridged_call_ids.contains(call_id) {
            continue;
        }
        m.insert("type".to_string(), json!("function_call_output"));
        if let Some(rest) = m
            .get("id")
            .and_then(Value::as_str)
            .and_then(|id| id.strip_prefix("ctco_"))
            .map(str::to_string)
        {
            m.insert("id".to_string(), json!(format!("fco_{rest}")));
        }
    }
}

/// Map upstream `fc_<suffix>` → `ctc_<suffix>` (losslessly reversible).
fn function_call_id_to_custom_tool_call_id(id: &str) -> String {
    if id.is_empty() || id.starts_with("ctc_") {
        return id.to_string();
    }
    if let Some(rest) = id.strip_prefix("fc_") {
        return format!("ctc_{rest}");
    }
    format!("ctc_{id}")
}

/// Reverse `function_call_id_to_custom_tool_call_id` for multi-turn passback.
fn custom_tool_call_id_to_function_call_id(id: &str) -> String {
    if id.is_empty() || id.starts_with("fc_") {
        return id.to_string();
    }
    if let Some(rest) = id.strip_prefix("ctc_") {
        return format!("fc_{rest}");
    }
    format!("fc_{id}")
}

/// Unwrap JSON-encoded `{"content": "..."}` function call arguments back into
/// the raw custom tool input string.
fn unwrap_custom_tool_arguments(arguments: &str) -> String {
    if arguments.is_empty() || arguments.len() > MAX_CUSTOM_TOOL_ARGUMENTS_LEN {
        return arguments.to_string();
    }
    let Ok(Value::Object(parsed)) = serde_json::from_str::<Value>(arguments) else {
        return arguments.to_string();
    };
    match parsed.get(CUSTOM_TOOL_CONTENT_PARAM) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => arguments.to_string(),
        Some(other) => other.to_string(),
    }
}

/// Rewrite a non-streaming Responses JSON body in place to restore bridged
/// custom tool calls, original custom tool definitions, and `tool_choice`.
pub fn rewrite_sap_responses_json_body(value: &mut Value, state: &SapResponsesBridgeState) -> bool {
    if !state.has_custom_tools() {
        return false;
    }
    let Some(obj) = value.as_object_mut() else {
        return false;
    };
    rewrite_response_object(obj, state)
}

fn rewrite_response_object(resp: &mut Map<String, Value>, state: &SapResponsesBridgeState) -> bool {
    let mut changed = false;

    if let Some(outputs) = resp.get_mut("output").and_then(Value::as_array_mut) {
        for entry in outputs.iter_mut() {
            let Some(item) = entry.as_object_mut() else {
                continue;
            };
            if item.get("type").and_then(Value::as_str) != Some("function_call") {
                continue;
            }
            let name = item.get("name").and_then(Value::as_str).unwrap_or("");
            if !state.is_custom_tool(name) {
                continue;
            }
            let orig_id = item
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            rewrite_function_call_item_fields(
                item,
                &function_call_id_to_custom_tool_call_id(&orig_id),
            );
            changed = true;
        }
    }

    if let Some(tools) = resp.get_mut("tools").and_then(Value::as_array_mut) {
        for entry in tools.iter_mut() {
            let is_fn = entry.get("type").and_then(Value::as_str) == Some("function");
            if !is_fn {
                continue;
            }
            if let Some(orig) = entry
                .get("name")
                .and_then(Value::as_str)
                .and_then(|name| state.custom_tools.get(name))
            {
                *entry = orig.clone();
                changed = true;
            }
        }
    }

    if state.tool_choice_bridged && resp.contains_key("tool_choice") {
        if let Some(orig_choice) = &state.original_tool_choice {
            resp.insert("tool_choice".to_string(), orig_choice.clone());
            changed = true;
        }
    }

    changed
}

fn rewrite_function_call_item_fields(item: &mut Map<String, Value>, custom_item_id: &str) {
    let args = item
        .get("arguments")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    item.insert("type".to_string(), json!("custom_tool_call"));
    if !custom_item_id.is_empty() {
        item.insert("id".to_string(), json!(custom_item_id));
    }
    item.insert(
        "input".to_string(),
        json!(unwrap_custom_tool_arguments(&args)),
    );
    item.remove("arguments");
}

struct BridgedCustomToolItem {
    custom_item_id: String,
    extractor: JsonContentFieldExtractor,
}

struct SapResponsesStreamState {
    bridge: SapResponsesBridgeState,
    /// Pool of active bridged items indexed by slot so both `item_id` and
    /// `output_index` lookups share the same incremental extractor.
    items: Vec<BridgedCustomToolItem>,
    by_item_id: HashMap<String, usize>,
    by_output_index: HashMap<i64, usize>,
}

impl SapResponsesStreamState {
    fn new(bridge: SapResponsesBridgeState) -> Self {
        Self {
            bridge,
            items: Vec::new(),
            by_item_id: HashMap::new(),
            by_output_index: HashMap::new(),
        }
    }

    fn register_item(&mut self, upstream_id: &str, output_index: Option<i64>) -> &str {
        let custom_item_id = function_call_id_to_custom_tool_call_id(upstream_id);
        let idx = self.items.len();
        self.items.push(BridgedCustomToolItem {
            custom_item_id,
            extractor: JsonContentFieldExtractor::default(),
        });
        if !upstream_id.is_empty() {
            self.by_item_id.insert(upstream_id.to_string(), idx);
        }
        if let Some(output_index) = output_index {
            self.by_output_index.insert(output_index, idx);
        }
        &self.items[idx].custom_item_id
    }

    fn lookup_item_mut(
        &mut self,
        upstream_id: &str,
        output_index: Option<i64>,
    ) -> Option<&mut BridgedCustomToolItem> {
        let idx = (!upstream_id.is_empty())
            .then(|| self.by_item_id.get(upstream_id).copied())
            .flatten()
            .or_else(|| output_index.and_then(|i| self.by_output_index.get(&i).copied()))?;
        self.items.get_mut(idx)
    }
}

/// Wrap a SAP AI Core Responses SSE byte stream:
/// - Synthesizes missing `event: <type>` lines (SAP omits them);
/// - Unwraps bridged `function_call` events back into `custom_tool_call` /
///   `response.custom_tool_call_input.delta` / `.done` events;
/// - Keeps all non-bridged `data:` JSON payloads untouched.
pub fn create_sap_responses_sse_stream<E>(
    stream: impl Stream<Item = Result<Bytes, E>> + Send + 'static,
    bridge: SapResponsesBridgeState,
) -> impl Stream<Item = Result<Bytes, std::io::Error>> + Send
where
    E: std::error::Error + Send + 'static,
{
    async_stream::stream! {
        let mut sse = SseBuffer::new();
        let mut state = SapResponsesStreamState::new(bridge);

        tokio::pin!(stream);

        while let Some(chunk) = stream.next().await {
            match chunk {
                Ok(bytes) => {
                    if let Err(error) = sse.try_push_bytes(&bytes) {
                        yield Err(error);
                        return;
                    }
                    while let Some(block) = sse.next_block() {
                        if block.trim().is_empty() {
                            continue;
                        }
                        if let Some(out) = rewrite_sap_responses_sse_block(block, &mut state) {
                            yield Ok(out);
                        }
                    }
                }
                Err(e) => {
                    yield Err(std::io::Error::other(e.to_string()));
                    return;
                }
            }
        }

        let tail = sse.take_tail();
        if !tail.trim().is_empty() {
            if let Some(out) = rewrite_sap_responses_sse_block(&tail, &mut state) {
                yield Ok(out);
            }
        }
    }
}

/// Rewrite one SSE block; returns `None` when a wrapper-only JSON delta chunk
/// should be suppressed.
fn rewrite_sap_responses_sse_block(
    block: &str,
    state: &mut SapResponsesStreamState,
) -> Option<Bytes> {
    let mut event_name: Option<&str> = None;
    let mut data_parts: Vec<&str> = Vec::new();
    for line in block.lines() {
        if let Some(event) = strip_sse_field(line, "event") {
            let trimmed = event.trim();
            if !trimmed.is_empty() {
                event_name = Some(trimmed);
            }
        }
        if let Some(data) = strip_sse_field(line, "data") {
            data_parts.push(data);
        }
    }

    if data_parts.is_empty() {
        return Some(Bytes::from(format!("{block}\n\n")));
    }

    let data = data_parts.join("\n");
    if data.trim() == "[DONE]" {
        return Some(Bytes::from(format!("{block}\n\n")));
    }

    let mut payload: Value = match serde_json::from_str(&data) {
        Ok(value) => value,
        Err(_) => return Some(Bytes::from(format!("{block}\n\n"))),
    };

    let json_type = payload
        .get("type")
        .and_then(Value::as_str)
        .map(str::to_string);

    // Fast path when no custom tools are bridged: preserve `data:` verbatim and
    // only prepend `event: <type>` if SAP omitted it.
    if !state.bridge.has_custom_tools() {
        return Some(passthrough_with_event_header(
            block,
            event_name,
            json_type.as_deref(),
        ));
    }

    let Some(obj) = payload.as_object_mut() else {
        return Some(passthrough_with_event_header(
            block,
            event_name,
            json_type.as_deref(),
        ));
    };

    match rewrite_stream_chunk_object(obj, state) {
        ChunkAction::Suppress => None,
        ChunkAction::Passthrough => Some(passthrough_with_event_header(
            block,
            event_name,
            json_type.as_deref(),
        )),
        ChunkAction::Emit(new_event_type) => {
            let serialized = serde_json::to_string(&payload).unwrap_or(data);
            let mut out = String::with_capacity(serialized.len() + new_event_type.len() + 20);
            if !new_event_type.is_empty() {
                out.push_str("event: ");
                out.push_str(&new_event_type);
                out.push('\n');
            }
            out.push_str("data: ");
            out.push_str(&serialized);
            out.push_str("\n\n");
            Some(Bytes::from(out))
        }
    }
}

fn passthrough_with_event_header(
    block: &str,
    existing_event: Option<&str>,
    json_type: Option<&str>,
) -> Bytes {
    if existing_event.is_none() {
        if let Some(event_type) = json_type.filter(|t| !t.is_empty()) {
            return Bytes::from(format!("event: {event_type}\n{block}\n\n"));
        }
    }
    Bytes::from(format!("{block}\n\n"))
}

enum ChunkAction {
    Passthrough,
    Suppress,
    Emit(String),
}

fn rewrite_stream_chunk_object(
    raw: &mut Map<String, Value>,
    state: &mut SapResponsesStreamState,
) -> ChunkAction {
    let event_type = raw
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    match event_type.as_str() {
        "response.output_item.added" => {
            let output_index = raw.get("output_index").and_then(Value::as_i64);
            let Some(item) = raw.get_mut("item").and_then(Value::as_object_mut) else {
                return ChunkAction::Passthrough;
            };
            if item.get("type").and_then(Value::as_str) != Some("function_call") {
                return ChunkAction::Passthrough;
            }
            let name = item.get("name").and_then(Value::as_str).unwrap_or("");
            if !state.bridge.is_custom_tool(name) {
                return ChunkAction::Passthrough;
            }
            let orig_id = item
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let custom_id = state.register_item(&orig_id, output_index).to_string();
            rewrite_function_call_item_fields(item, &custom_id);
            ChunkAction::Emit(event_type)
        }

        "response.function_call_arguments.delta" => {
            let item_id = raw
                .get("item_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let output_index = raw.get("output_index").and_then(Value::as_i64);
            let Some(bridged) = state.lookup_item_mut(&item_id, output_index) else {
                return ChunkAction::Passthrough;
            };
            let delta = raw.get("delta").and_then(Value::as_str).unwrap_or("");
            let extracted = bridged.extractor.feed(delta);
            if extracted.is_empty() {
                // Suppress wrapper-only JSON chunks like `{"content":"` or `"}`.
                return ChunkAction::Suppress;
            }
            let custom_id = bridged.custom_item_id.clone();
            const CUSTOM_DELTA_EVENT: &str = "response.custom_tool_call_input.delta";
            raw.insert("type".to_string(), json!(CUSTOM_DELTA_EVENT));
            raw.insert("item_id".to_string(), json!(custom_id));
            raw.insert("delta".to_string(), json!(extracted));
            ChunkAction::Emit(CUSTOM_DELTA_EVENT.to_string())
        }

        "response.function_call_arguments.done" => {
            let item_id = raw
                .get("item_id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let output_index = raw.get("output_index").and_then(Value::as_i64);
            let custom_id = if let Some(bridged) = state.lookup_item_mut(&item_id, output_index) {
                bridged.custom_item_id.clone()
            } else if raw
                .get("name")
                .and_then(Value::as_str)
                .is_some_and(|n| state.bridge.is_custom_tool(n))
            {
                function_call_id_to_custom_tool_call_id(&item_id)
            } else {
                return ChunkAction::Passthrough;
            };

            let args = raw
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            const CUSTOM_DONE_EVENT: &str = "response.custom_tool_call_input.done";
            raw.insert("type".to_string(), json!(CUSTOM_DONE_EVENT));
            raw.insert("item_id".to_string(), json!(custom_id));
            raw.insert(
                "input".to_string(),
                json!(unwrap_custom_tool_arguments(&args)),
            );
            raw.remove("arguments");
            raw.remove("name");
            ChunkAction::Emit(CUSTOM_DONE_EVENT.to_string())
        }

        "response.output_item.done" => {
            let output_index = raw.get("output_index").and_then(Value::as_i64);
            let Some(item) = raw.get_mut("item").and_then(Value::as_object_mut) else {
                return ChunkAction::Passthrough;
            };
            if item.get("type").and_then(Value::as_str) != Some("function_call") {
                return ChunkAction::Passthrough;
            }
            let name = item.get("name").and_then(Value::as_str).unwrap_or("");
            if !state.bridge.is_custom_tool(name) {
                return ChunkAction::Passthrough;
            }
            let orig_id = item
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let custom_id = state
                .lookup_item_mut(&orig_id, output_index)
                .map(|b| b.custom_item_id.clone())
                .unwrap_or_else(|| function_call_id_to_custom_tool_call_id(&orig_id));
            rewrite_function_call_item_fields(item, &custom_id);
            ChunkAction::Emit(event_type)
        }

        _ => {
            // Lifecycle events embed the full response object under "response".
            if let Some(resp_obj) = raw.get_mut("response").and_then(Value::as_object_mut) {
                if rewrite_response_object(resp_obj, &state.bridge) {
                    return ChunkAction::Emit(event_type);
                }
            }
            ChunkAction::Passthrough
        }
    }
}

/// Incrementally extracts and JSON-unescapes the string value of the top-level
/// `"content"` property from streamed JSON object chunks such as
/// `{"content":"*** Begin Patch\n..."}`.
///
/// Handles arbitrary chunk boundaries (including split escape sequences, split
/// `\uXXXX` escapes, UTF-16 surrogate pairs, and multi-byte UTF-8 sequences)
/// and safely skips unexpected non-`"content"` keys.
#[derive(Default)]
struct JsonContentFieldExtractor {
    state: ExtractorState,
    key_buf: String,
    key_escape: bool,
    hex_buf: [u8; 4],
    hex_count: usize,
    pending_surrogate: Option<u16>,
    /// Accumulates split UTF-8 bytes inside the `"content"` string value.
    utf8_buf: Vec<u8>,
    skip_in_string: bool,
    skip_escape: bool,
    skip_depth: usize,
}

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum ExtractorState {
    #[default]
    SeekOpenBrace,
    SeekKey,
    InKey,
    SeekColon,
    SeekValue,
    InContentString,
    InContentEscape,
    InContentUnicodeHex,
    SkipValue,
    Done,
}

fn is_json_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

impl JsonContentFieldExtractor {
    fn flush_utf8(&mut self, out: &mut String) {
        if self.utf8_buf.is_empty() {
            return;
        }
        match std::str::from_utf8(&self.utf8_buf) {
            Ok(valid) => {
                out.push_str(valid);
                self.utf8_buf.clear();
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    if let Ok(valid) = std::str::from_utf8(&self.utf8_buf[..valid_len]) {
                        out.push_str(valid);
                    }
                    self.utf8_buf.drain(..valid_len);
                }
                if let Some(error_len) = err.error_len() {
                    out.push(char::REPLACEMENT_CHARACTER);
                    self.utf8_buf.drain(..error_len);
                }
            }
        }
    }

    fn flush_pending_surrogate(&mut self, out: &mut String) {
        if self.pending_surrogate.take().is_some() {
            out.push(char::REPLACEMENT_CHARACTER);
        }
    }

    fn feed(&mut self, chunk: &str) -> String {
        if self.state == ExtractorState::Done || chunk.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        for &b in chunk.as_bytes() {
            match self.state {
                ExtractorState::SeekOpenBrace => {
                    if is_json_ws(b) {
                        continue;
                    }
                    if b == b'{' {
                        self.state = ExtractorState::SeekKey;
                    } else {
                        self.state = ExtractorState::Done;
                        return out;
                    }
                }
                ExtractorState::SeekKey => {
                    if is_json_ws(b) || b == b',' {
                        continue;
                    }
                    if b == b'"' {
                        self.key_buf.clear();
                        self.key_escape = false;
                        self.state = ExtractorState::InKey;
                    } else {
                        self.state = ExtractorState::Done;
                        return out;
                    }
                }
                ExtractorState::InKey => {
                    if self.key_escape {
                        self.key_buf.push(b as char);
                        self.key_escape = false;
                        continue;
                    }
                    match b {
                        b'\\' => self.key_escape = true,
                        b'"' => self.state = ExtractorState::SeekColon,
                        _ => self.key_buf.push(b as char),
                    }
                }
                ExtractorState::SeekColon => {
                    if is_json_ws(b) {
                        continue;
                    }
                    if b == b':' {
                        self.state = ExtractorState::SeekValue;
                    } else {
                        self.state = ExtractorState::Done;
                        return out;
                    }
                }
                ExtractorState::SeekValue => {
                    if is_json_ws(b) {
                        continue;
                    }
                    if self.key_buf == CUSTOM_TOOL_CONTENT_PARAM && b == b'"' {
                        self.state = ExtractorState::InContentString;
                        continue;
                    }
                    self.skip_in_string = b == b'"';
                    self.skip_escape = false;
                    self.skip_depth = usize::from(matches!(b, b'{' | b'['));
                    self.state = ExtractorState::SkipValue;
                }
                ExtractorState::SkipValue => {
                    if self.skip_in_string {
                        if self.skip_escape {
                            self.skip_escape = false;
                            continue;
                        }
                        if b == b'\\' {
                            self.skip_escape = true;
                            continue;
                        }
                        if b == b'"' {
                            self.skip_in_string = false;
                            if self.skip_depth == 0 {
                                self.state = ExtractorState::SeekKey;
                            }
                        }
                        continue;
                    }
                    match b {
                        b'"' => self.skip_in_string = true,
                        b'{' | b'[' => self.skip_depth += 1,
                        b'}' | b']' => {
                            if self.skip_depth > 0 {
                                self.skip_depth -= 1;
                                if self.skip_depth == 0 {
                                    self.state = ExtractorState::SeekKey;
                                }
                            } else if b == b'}' {
                                self.state = ExtractorState::Done;
                                return out;
                            }
                        }
                        b',' if self.skip_depth == 0 => {
                            self.state = ExtractorState::SeekKey;
                        }
                        _ => {}
                    }
                }
                ExtractorState::InContentString => match b {
                    b'\\' => {
                        self.flush_utf8(&mut out);
                        self.state = ExtractorState::InContentEscape;
                    }
                    b'"' => {
                        self.flush_utf8(&mut out);
                        self.flush_pending_surrogate(&mut out);
                        self.state = ExtractorState::Done;
                        return out;
                    }
                    _ => {
                        self.flush_pending_surrogate(&mut out);
                        self.utf8_buf.push(b);
                        self.flush_utf8(&mut out);
                    }
                },
                ExtractorState::InContentEscape => {
                    if b == b'u' {
                        self.hex_count = 0;
                        self.state = ExtractorState::InContentUnicodeHex;
                        continue;
                    }
                    self.flush_pending_surrogate(&mut out);
                    match b {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => out.push(b as char),
                    }
                    self.state = ExtractorState::InContentString;
                }
                ExtractorState::InContentUnicodeHex => {
                    self.hex_buf[self.hex_count] = b;
                    self.hex_count += 1;
                    if self.hex_count < 4 {
                        continue;
                    }
                    let hex_str = std::str::from_utf8(&self.hex_buf).unwrap_or("");
                    match u16::from_str_radix(hex_str, 16) {
                        Ok(unit) => {
                            if let Some(high) = self.pending_surrogate.take() {
                                if (0xDC00..=0xDFFF).contains(&unit) {
                                    let combined = 0x10000
                                        + (((high as u32) - 0xD800) << 10)
                                        + ((unit as u32) - 0xDC00);
                                    out.push(
                                        char::from_u32(combined)
                                            .unwrap_or(char::REPLACEMENT_CHARACTER),
                                    );
                                } else {
                                    out.push(char::REPLACEMENT_CHARACTER);
                                    if (0xD800..=0xDBFF).contains(&unit) {
                                        self.pending_surrogate = Some(unit);
                                    } else {
                                        out.push(
                                            char::from_u32(unit as u32)
                                                .unwrap_or(char::REPLACEMENT_CHARACTER),
                                        );
                                    }
                                }
                            } else if (0xD800..=0xDBFF).contains(&unit) {
                                self.pending_surrogate = Some(unit);
                            } else if (0xDC00..=0xDFFF).contains(&unit) {
                                out.push(char::REPLACEMENT_CHARACTER);
                            } else {
                                out.push(
                                    char::from_u32(unit as u32)
                                        .unwrap_or(char::REPLACEMENT_CHARACTER),
                                );
                            }
                        }
                        Err(_) => {
                            self.flush_pending_surrogate(&mut out);
                            out.push(char::REPLACEMENT_CHARACTER);
                        }
                    }
                    self.state = ExtractorState::InContentString;
                }
                ExtractorState::Done => return out,
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::stream;

    #[test]
    fn strips_reasoning_encrypted_content_keeping_id() {
        let mut body = json!({
            "model": "gpt-6.1-sol",
            "include": ["reasoning.encrypted_content"],
            "input": [
                { "type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "gAAAA-secret" },
                { "type": "message", "role": "user", "content": "hi" }
            ]
        });
        let state = shape_sap_responses_body(&mut body);
        assert!(!state.has_custom_tools());
        assert_eq!(body.pointer("/input/0/id"), Some(&json!("rs_1")));
        assert_eq!(body.pointer("/input/0/encrypted_content"), None);
        // `include` stays untouched — SAP only chokes on re-submitted encrypted_content.
        assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
    }

    #[test]
    fn bridges_custom_tool_tool_choice_and_history_and_strips_unsupported() {
        let mut body = json!({
            "model": "gpt-6.1-sol",
            "tools": [
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a patch",
                    "format": { "type": "grammar", "syntax": "lark", "definition": "start: TEXT" }
                },
                { "type": "function", "name": "shell", "parameters": { "type": "object" } },
                { "type": "web_search" },
                { "type": "tool_search" }
            ],
            "tool_choice": { "type": "custom", "name": "apply_patch" },
            "input": [
                { "type": "reasoning", "id": "rs_1", "encrypted_content": "enc" },
                { "type": "custom_tool_call", "id": "ctc_123", "call_id": "call_1", "name": "apply_patch", "input": "*** Begin Patch\n" },
                { "type": "custom_tool_call_output", "id": "ctco_123", "call_id": "call_1", "output": "ok" }
            ]
        });

        let state = shape_sap_responses_body(&mut body);
        assert!(state.has_custom_tools());

        // Tools: custom bridged to function, regular function kept, web_search/tool_search stripped.
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["type"], json!("function"));
        assert_eq!(tools[0]["name"], json!("apply_patch"));
        assert!(tools[0]["description"]
            .as_str()
            .unwrap()
            .contains("```lark\nstart: TEXT\n```"));
        assert_eq!(tools[0]["parameters"]["required"], json!(["content"]));
        assert_eq!(tools[1]["name"], json!("shell"));

        // tool_choice bridged to function.
        assert_eq!(
            body["tool_choice"],
            json!({ "type": "function", "name": "apply_patch" })
        );

        // Input items: reasoning encrypted_content dropped, custom_tool_call/output bridged.
        assert_eq!(body.pointer("/input/0/encrypted_content"), None);
        assert_eq!(body.pointer("/input/1/type"), Some(&json!("function_call")));
        assert_eq!(body.pointer("/input/1/id"), Some(&json!("fc_123")));
        assert_eq!(body.pointer("/input/1/input"), None);
        assert_eq!(
            unwrap_custom_tool_arguments(
                body.pointer("/input/1/arguments")
                    .unwrap()
                    .as_str()
                    .unwrap()
            ),
            "*** Begin Patch\n"
        );
        assert_eq!(
            body.pointer("/input/2/type"),
            Some(&json!("function_call_output"))
        );
        assert_eq!(body.pointer("/input/2/id"), Some(&json!("fco_123")));
    }

    #[test]
    fn rewrites_non_streaming_response_back_to_custom_tool_call() {
        let mut req = json!({
            "tools": [{ "type": "custom", "name": "apply_patch", "description": "Patch" }],
            "tool_choice": { "type": "custom", "name": "apply_patch" }
        });
        let state = shape_sap_responses_body(&mut req);

        let mut resp = json!({
            "id": "resp_1",
            "tools": [{ "type": "function", "name": "apply_patch" }],
            "tool_choice": { "type": "function", "name": "apply_patch" },
            "output": [{
                "type": "function_call",
                "id": "fc_abc",
                "call_id": "call_9",
                "name": "apply_patch",
                "arguments": "{\"content\":\"*** Begin Patch\\n+hi\"}"
            }]
        });

        assert!(rewrite_sap_responses_json_body(&mut resp, &state));
        assert_eq!(
            resp.pointer("/output/0/type"),
            Some(&json!("custom_tool_call"))
        );
        assert_eq!(resp.pointer("/output/0/id"), Some(&json!("ctc_abc")));
        assert_eq!(
            resp.pointer("/output/0/input"),
            Some(&json!("*** Begin Patch\n+hi"))
        );
        assert_eq!(resp.pointer("/output/0/arguments"), None);
        assert_eq!(resp.pointer("/tools/0/type"), Some(&json!("custom")));
        assert_eq!(
            resp["tool_choice"],
            json!({ "type": "custom", "name": "apply_patch" })
        );
    }

    #[tokio::test]
    async fn sse_stream_synthesizes_event_headers_and_unwraps_split_custom_deltas() {
        let mut req = json!({
            "tools": [{ "type": "custom", "name": "apply_patch", "description": "Patch" }]
        });
        let state = shape_sap_responses_body(&mut req);

        // SAP omits `event:` lines; deltas are split across escape sequences and UTF-16 surrogates.
        // Note: inside the outer JSON `"delta"` string, inner JSON backslashes are doubled (`\\`).
        let raw_events = vec![
            r#"data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_42","call_id":"call_1","name":"apply_patch","arguments":""}}"#,
            r#"data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_42","delta":"{\"con"}"#,
            r#"data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_42","delta":"tent\":\"line1\\"}"#,
            r#"data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_42","delta":"n\\uD83D"}"#,
            r#"data: {"type":"response.function_call_arguments.delta","output_index":0,"item_id":"fc_42","delta":"\\uDE00\"}"}"#,
            r#"data: {"type":"response.function_call_arguments.done","output_index":0,"item_id":"fc_42","name":"apply_patch","arguments":"{\"content\":\"line1\\n😀\"}"}"#,
            r#"data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","id":"fc_42","call_id":"call_1","name":"apply_patch","arguments":"{\"content\":\"line1\\n😀\"}"}}"#,
            r#"data: {"type":"response.completed","response":{"id":"resp_1","tools":[{"type":"function","name":"apply_patch"}],"output":[{"type":"function_call","id":"fc_42","call_id":"call_1","name":"apply_patch","arguments":"{\"content\":\"line1\\n😀\"}"}]}}"#,
        ];
        let payload = format!("{}\n\n", raw_events.join("\n\n"));
        let upstream = stream::iter(vec![Ok::<Bytes, std::io::Error>(Bytes::from(payload))]);

        let out_stream = create_sap_responses_sse_stream(upstream, state);
        let collected: Vec<String> = out_stream
            .map(|res| String::from_utf8(res.unwrap().to_vec()).unwrap())
            .collect()
            .await;

        let joined = collected.concat();
        assert!(joined.contains("event: response.output_item.added\n"));
        assert!(joined.contains("event: response.custom_tool_call_input.delta\n"));
        assert!(joined.contains("event: response.custom_tool_call_input.done\n"));
        assert!(joined.contains("event: response.output_item.done\n"));
        assert!(joined.contains("event: response.completed\n"));

        // Reconstruct streamed deltas — must equal "line1\n😀".
        let mut combined_delta = String::new();
        for block in &collected {
            if block.contains("event: response.custom_tool_call_input.delta") {
                let data_line = block
                    .lines()
                    .find_map(|l| l.strip_prefix("data: "))
                    .unwrap();
                let v: Value = serde_json::from_str(data_line).unwrap();
                assert_eq!(v["item_id"], json!("ctc_42"));
                combined_delta.push_str(v["delta"].as_str().unwrap());
            }
        }
        assert_eq!(combined_delta, "line1\n😀");

        // Verify completed event restored custom tool call & tool definition.
        let completed_block = collected
            .iter()
            .find(|b| b.contains("event: response.completed"))
            .unwrap();
        let completed_json: Value = serde_json::from_str(
            completed_block
                .lines()
                .find_map(|l| l.strip_prefix("data: "))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            completed_json.pointer("/response/output/0/type"),
            Some(&json!("custom_tool_call"))
        );
        assert_eq!(
            completed_json.pointer("/response/output/0/input"),
            Some(&json!("line1\n😀"))
        );
        assert_eq!(
            completed_json.pointer("/response/tools/0/type"),
            Some(&json!("custom"))
        );
    }

    #[tokio::test]
    async fn sse_stream_synthesizes_event_header_without_custom_tools() {
        let upstream = stream::iter(vec![Ok::<Bytes, std::io::Error>(Bytes::from(
            "data: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n",
        ))]);
        let out: Vec<String> =
            create_sap_responses_sse_stream(upstream, SapResponsesBridgeState::default())
                .map(|r| String::from_utf8(r.unwrap().to_vec()).unwrap())
                .collect()
                .await;
        assert_eq!(
            out.concat(),
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"hi\"}\n\n"
        );
    }

    #[test]
    fn extractor_skips_non_content_keys_and_handles_multibyte_utf8() {
        let mut ext = JsonContentFieldExtractor::default();
        let chunks = [
            r#"{"meta":{"nested":[1,"a\"b"]},"con"#,
            r#"tent":"你好"#,
            r#"\t世界\"ok\""}"#,
        ];
        let combined: String = chunks.iter().map(|c| ext.feed(c)).collect();
        assert_eq!(combined, "你好\t世界\"ok\"");
    }

    #[test]
    fn bridges_allowed_tools_tool_choice_and_restores_on_response() {
        let mut req = json!({
            "tools": [
                { "type": "custom", "name": "apply_patch", "description": "Patch" },
                { "type": "function", "name": "shell" },
                { "type": "web_search" }
            ],
            "tool_choice": {
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [
                    { "type": "custom", "name": "apply_patch" },
                    { "type": "function", "name": "shell" },
                    { "type": "web_search" }
                ]
            }
        });
        let state = shape_sap_responses_body(&mut req);
        assert_eq!(
            req["tool_choice"],
            json!({
                "type": "allowed_tools",
                "mode": "auto",
                "tools": [
                    { "type": "function", "name": "apply_patch" },
                    { "type": "function", "name": "shell" }
                ]
            })
        );

        let mut resp = json!({ "tool_choice": req["tool_choice"] });
        assert!(rewrite_sap_responses_json_body(&mut resp, &state));
        assert_eq!(
            resp.pointer("/tool_choice/tools/0/type"),
            Some(&json!("custom"))
        );
    }
}
