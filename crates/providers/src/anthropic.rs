//! Anthropic Messages API 实现(直连 HTTP,不依赖任何官方 SDK)。
//!
//! fons-core 的消息块 serde 表示与 Anthropic 线格式刻意对齐
//! (`type: text | tool_use | tool_result`),此处可直接序列化;
//! 其他厂商(OpenAI 兼容格式)在各自实现里做转换。

use async_trait::async_trait;
use fons_core::{ContentBlock, Message, Role, StopReason, ToolSpec, Usage};
use serde::Deserialize;

use crate::provider::{Capabilities, ChatRequest, ChatResponse, Provider, ProviderError};

const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const API_VERSION: &str = "2023-06-01";

pub struct AnthropicProvider {
    client: reqwest::Client,
    base_url: String,
    api_key: String,
}

impl AnthropicProvider {
    /// base_url 可换成任何 Anthropic 兼容端点(代理/中转)。
    pub fn new(api_key: impl Into<String>, base_url: Option<String>) -> Self {
        Self {
            client: reqwest::Client::new(),
            base_url: base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_string()),
            api_key: api_key.into(),
        }
    }
}

#[derive(serde::Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    max_tokens: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<&'a str>,
    messages: &'a [Message],
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    tools: &'a [ToolSpec],
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    stream: bool,
}

#[derive(Deserialize)]
struct WireResponse {
    content: Vec<ContentBlock>,
    stop_reason: Option<String>,
    usage: WireUsage,
}

#[derive(Deserialize)]
struct WireUsage {
    input_tokens: u64,
    output_tokens: u64,
}

#[async_trait]
impl Provider for AnthropicProvider {
    fn name(&self) -> &'static str {
        "anthropic"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            tools: true,
            streaming: true,
        }
    }

    async fn chat(&self, req: ChatRequest) -> Result<ChatResponse, ProviderError> {
        let wire = WireRequest {
            model: &req.model,
            max_tokens: req.max_tokens,
            system: req.system.as_deref(),
            messages: &req.messages,
            tools: &req.tools,
            stream: false,
        };
        let resp = self
            .client
            .post(format!("{}/v1/messages", self.base_url))
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", API_VERSION)
            .json(&wire)
            .send()
            .await?;

        let status = resp.status();
        let body = resp.text().await?;
        if !status.is_success() {
            return Err(ProviderError::Api {
                status: status.as_u16(),
                body,
            });
        }
        let wire: WireResponse =
            serde_json::from_str(&body).map_err(|e| ProviderError::Parse(e.to_string()))?;

        let stop_reason = match wire.stop_reason.as_deref() {
            Some("end_turn") => StopReason::EndTurn,
            Some("tool_use") => StopReason::ToolUse,
            Some("max_tokens") => StopReason::MaxTokens,
            Some("stop_sequence") => StopReason::StopSequence,
            _ => StopReason::Other,
        };
        Ok(ChatResponse {
            message: Message {
                role: Role::Assistant,
                content: wire.content,
            },
            stop_reason,
            usage: Usage {
                input_tokens: wire.usage.input_tokens,
                output_tokens: wire.usage.output_tokens,
            },
        })
    }

    /// SSE 流式:文本增量实时下发;工具调用的 partial_json 逐块累积,
    /// content_block_stop 时定型;message_delta 给出 stop_reason 与输出用量。
    async fn chat_stream(
        &self,
        req: ChatRequest,
        delta_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<ChatResponse, ProviderError> {
        use futures::StreamExt;

        let wire = WireRequest {
            model: &req.model,
            max_tokens: req.max_tokens,
            system: req.system.as_deref(),
            messages: &req.messages,
            tools: &req.tools,
            stream: true,
        };
        let resp = self
            .client
            .post(format!("{}/v1/messages", self.base_url))
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", API_VERSION)
            .json(&wire)
            .send()
            .await?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await?;
            return Err(ProviderError::Api {
                status: status.as_u16(),
                body,
            });
        }

        // 按事件 index 组装内容块(中转的 index 可能不连续,不能用 Vec 位置对齐);
        // tool_use 的 input JSON 以字符串累积
        let mut blocks: std::collections::BTreeMap<u64, ContentBlock> =
            std::collections::BTreeMap::new();
        let mut partial_jsons: std::collections::BTreeMap<u64, String> =
            std::collections::BTreeMap::new();
        let mut usage = Usage::default();
        let mut stop_reason = StopReason::Other;
        let mut framer = crate::provider::SseFramer::new();
        let mut stream = resp.bytes_stream();

        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            for data in framer.feed(&String::from_utf8_lossy(&chunk)) {
                if std::env::var_os("FONS_DEBUG_SSE").is_some() {
                    eprintln!("[SSE] {data}");
                }
                let Ok(ev) = serde_json::from_str::<serde_json::Value>(&data) else {
                    continue;
                };
                match ev["type"].as_str().unwrap_or("") {
                    "message_start" => {
                        usage.input_tokens =
                            ev["message"]["usage"]["input_tokens"].as_u64().unwrap_or(0);
                    }
                    "content_block_start" => {
                        let idx = ev["index"].as_u64().unwrap_or(0);
                        let block = &ev["content_block"];
                        let is_tool = block["type"] == "tool_use";
                        blocks.insert(
                            idx,
                            if is_tool {
                                ContentBlock::ToolUse {
                                    id: block["id"].as_str().unwrap_or("").to_string(),
                                    name: block["name"].as_str().unwrap_or("").to_string(),
                                    // 兼容"伪流式"中转:start 事件可能直接带完整 input
                                    input: if block["input"].is_object() {
                                        block["input"].clone()
                                    } else {
                                        serde_json::json!({})
                                    },
                                }
                            } else {
                                // thinking 等未知类型按空文本占位,收尾时过滤
                                ContentBlock::Text {
                                    text: block["text"].as_str().unwrap_or("").to_string(),
                                }
                            },
                        );
                        if is_tool {
                            partial_jsons.insert(idx, String::new());
                        }
                    }
                    "content_block_delta" => {
                        let idx = ev["index"].as_u64().unwrap_or(0);
                        let delta = &ev["delta"];
                        match delta["type"].as_str().unwrap_or("") {
                            "text_delta" => {
                                let t = delta["text"].as_str().unwrap_or("");
                                if let Some(ContentBlock::Text { text }) = blocks.get_mut(&idx) {
                                    text.push_str(t);
                                }
                                let _ = delta_tx.send(t.to_string());
                            }
                            "input_json_delta" => {
                                if let Some(buf) = partial_jsons.get_mut(&idx) {
                                    buf.push_str(delta["partial_json"].as_str().unwrap_or(""));
                                }
                            }
                            _ => {}
                        }
                    }
                    "content_block_stop" => {
                        let idx = ev["index"].as_u64().unwrap_or(0);
                        if let (Some(ContentBlock::ToolUse { input, .. }), Some(buf)) =
                            (blocks.get_mut(&idx), partial_jsons.get(&idx))
                        {
                            // 有增量才覆盖(否则保留 start 事件带来的完整 input);
                            // 坏 JSON 视为空对象,交给工具层报参数错
                            if !buf.trim().is_empty() {
                                *input = serde_json::from_str(buf)
                                    .unwrap_or_else(|_| serde_json::json!({}));
                            }
                        }
                    }
                    "message_delta" => {
                        stop_reason = match ev["delta"]["stop_reason"].as_str() {
                            Some("end_turn") => StopReason::EndTurn,
                            Some("tool_use") => StopReason::ToolUse,
                            Some("max_tokens") => StopReason::MaxTokens,
                            Some("stop_sequence") => StopReason::StopSequence,
                            _ => stop_reason,
                        };
                        if let Some(n) = ev["usage"]["output_tokens"].as_u64() {
                            usage.output_tokens = n;
                        }
                    }
                    "error" => {
                        return Err(ProviderError::Api {
                            status: 200,
                            body: data,
                        });
                    }
                    _ => {} // ping / message_stop
                }
            }
        }

        Ok(ChatResponse {
            message: Message {
                role: Role::Assistant,
                // 过滤空文本占位块(thinking 等未知类型)
                content: blocks
                    .into_values()
                    .filter(|b| !matches!(b, ContentBlock::Text { text } if text.is_empty()))
                    .collect(),
            },
            stop_reason,
            usage,
        })
    }
}
