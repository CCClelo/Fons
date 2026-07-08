//! OpenAI Chat Completions 兼容实现(覆盖 OpenAI 本家与大量兼容中转)。
//!
//! 与中立消息模型的转换在此处完成,不外泄到 engine:
//! - ToolResult 块 → 独立的 `role:"tool"` 消息;
//! - ToolUse 块 → assistant 消息的 `tool_calls`(arguments 是 JSON 字符串);
//! - 响应侧再逆向转换回 ContentBlock。

use async_trait::async_trait;
use fons_core::{ContentBlock, Message, Role, StopReason, ToolSpec, Usage};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::provider::{Capabilities, ChatRequest, ChatResponse, Provider, ProviderError};

pub struct OpenAiCompatProvider {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
}

impl OpenAiCompatProvider {
    pub fn new(api_key: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: base_url.into(),
            api_key: api_key.into(),
        }
    }

    /// 中立消息 → OpenAI 线格式(一条内部消息可能展开为多条)。
    fn to_wire_messages(system: Option<&str>, messages: &[Message]) -> Vec<Value> {
        let mut out = Vec::new();
        if let Some(sys) = system {
            out.push(json!({"role": "system", "content": sys}));
        }
        for m in messages {
            match m.role {
                Role::User => {
                    // 工具结果先展开为 tool 消息,剩余文本合并为一条 user 消息
                    let mut texts = Vec::new();
                    for b in &m.content {
                        match b {
                            ContentBlock::ToolResult {
                                tool_use_id,
                                content,
                                is_error,
                            } => out.push(json!({
                                "role": "tool",
                                "tool_call_id": tool_use_id,
                                "content": if *is_error {
                                    format!("[error] {content}")
                                } else {
                                    content.clone()
                                },
                            })),
                            ContentBlock::Text { text } => texts.push(text.as_str()),
                            ContentBlock::ToolUse { .. } => {} // 不变量:user 消息无 ToolUse
                        }
                    }
                    if !texts.is_empty() {
                        out.push(json!({"role": "user", "content": texts.join("\n")}));
                    }
                }
                Role::Assistant => {
                    let text = m.plain_text();
                    let tool_calls: Vec<Value> = m
                        .tool_uses()
                        .into_iter()
                        .map(|(id, name, input)| {
                            json!({
                                "id": id,
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": input.to_string(),
                                },
                            })
                        })
                        .collect();
                    let mut msg = json!({"role": "assistant"});
                    msg["content"] = if text.is_empty() {
                        Value::Null
                    } else {
                        Value::String(text)
                    };
                    if !tool_calls.is_empty() {
                        msg["tool_calls"] = Value::Array(tool_calls);
                    }
                    out.push(msg);
                }
            }
        }
        out
    }
}

#[derive(Deserialize)]
struct WireResponse {
    choices: Vec<WireChoice>,
    #[serde(default)]
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct WireChoice {
    message: WireMessage,
    finish_reason: Option<String>,
}

#[derive(Deserialize)]
struct WireMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<WireToolCall>,
}

#[derive(Deserialize)]
struct WireToolCall {
    id: String,
    function: WireFunction,
}

#[derive(Deserialize)]
struct WireFunction {
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
struct WireUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
}

#[async_trait]
impl Provider for OpenAiCompatProvider {
    fn name(&self) -> &'static str {
        "openai-compat"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            tools: true,
            streaming: false,
        }
    }

    async fn chat(&self, req: ChatRequest) -> Result<ChatResponse, ProviderError> {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|t: &ToolSpec| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                })
            })
            .collect();
        let mut body = json!({
            "model": req.model,
            "max_tokens": req.max_tokens,
            "messages": Self::to_wire_messages(req.system.as_deref(), &req.messages),
        });
        if !tools.is_empty() {
            body["tools"] = Value::Array(tools);
        }

        let resp = self
            .client
            .post(format!("{}/v1/chat/completions", self.base_url))
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await?;
        let status = resp.status();
        let text = resp.text().await?;
        if !status.is_success() {
            return Err(ProviderError::Api {
                status: status.as_u16(),
                body: text,
            });
        }
        let wire: WireResponse =
            serde_json::from_str(&text).map_err(|e| ProviderError::Parse(e.to_string()))?;
        let choice = wire
            .choices
            .into_iter()
            .next()
            .ok_or_else(|| ProviderError::Parse("choices 为空".to_string()))?;

        let mut content = Vec::new();
        if let Some(t) = choice.message.content {
            if !t.is_empty() {
                content.push(ContentBlock::Text { text: t });
            }
        }
        for tc in choice.message.tool_calls {
            // arguments 是 JSON 字符串;坏 JSON 视为空对象交给工具层报参数错,
            // 不在此处让整轮失败
            let input: Value = serde_json::from_str(&tc.function.arguments)
                .unwrap_or_else(|_| json!({}));
            content.push(ContentBlock::ToolUse {
                id: tc.id,
                name: tc.function.name,
                input,
            });
        }
        let stop_reason = match choice.finish_reason.as_deref() {
            Some("stop") => StopReason::EndTurn,
            Some("tool_calls") | Some("function_call") => StopReason::ToolUse,
            Some("length") => StopReason::MaxTokens,
            _ => StopReason::Other,
        };
        let usage = wire
            .usage
            .map(|u| Usage {
                input_tokens: u.prompt_tokens,
                output_tokens: u.completion_tokens,
            })
            .unwrap_or_default();
        Ok(ChatResponse {
            message: Message {
                role: Role::Assistant,
                content,
            },
            stop_reason,
            usage,
        })
    }
}
