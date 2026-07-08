//! Provider trait:engine 看到的唯一 LLM 接口。

use async_trait::async_trait;
use fons_core::{Message, StopReason, ToolSpec, Usage};

#[derive(Debug, thiserror::Error)]
pub enum ProviderError {
    #[error("网络请求失败: {0}")]
    Http(#[from] reqwest::Error),
    #[error("API 返回错误 (HTTP {status}): {body}")]
    Api { status: u16, body: String },
    #[error("响应解析失败: {0}")]
    Parse(String),
}

/// 能力声明:engine 据此决定怎么用(而不是 if provider_name == "xxx")。
#[derive(Debug, Clone, Copy)]
pub struct Capabilities {
    pub tools: bool,
    pub streaming: bool,
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub system: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub max_tokens: u32,
}

#[derive(Debug, Clone)]
pub struct ChatResponse {
    /// 助手回复(可能同时含文本块与工具调用块)。
    pub message: Message,
    pub stop_reason: StopReason,
    pub usage: Usage,
}

#[async_trait]
pub trait Provider: Send + Sync {
    fn name(&self) -> &'static str;
    fn capabilities(&self) -> Capabilities;
    /// 非流式单次补全(简单场景与不支持流式厂商的回退)。
    async fn chat(&self, req: ChatRequest) -> Result<ChatResponse, ProviderError>;
    /// 流式补全:文本增量实时发到 delta_tx,完整响应(含工具调用)最终返回。
    /// 默认实现回退到非流式——把整段文本作为单个增量发出,engine 无需分支。
    async fn chat_stream(
        &self,
        req: ChatRequest,
        delta_tx: tokio::sync::mpsc::UnboundedSender<String>,
    ) -> Result<ChatResponse, ProviderError> {
        let resp = self.chat(req).await?;
        let text = resp.message.plain_text();
        if !text.is_empty() {
            let _ = delta_tx.send(text);
        }
        Ok(resp)
    }
}

/// SSE 增量解析的共享小件:按空行分帧,抽出 `data:` 行。
/// 两个 provider 的 SSE 帧结构相同,只有事件负载不同。
pub(crate) struct SseFramer {
    buf: String,
}

impl SseFramer {
    pub(crate) fn new() -> Self {
        Self { buf: String::new() }
    }

    /// 喂入一段字节,返回其中完整帧的 data 负载(可能 0~N 条)。
    pub(crate) fn feed(&mut self, chunk: &str) -> Vec<String> {
        // 统一换行为 \n(处理 \r\n 跨 chunk 断开的边界)
        if self.buf.ends_with('\r') && chunk.starts_with('\n') {
            self.buf.pop();
            self.buf.push('\n');
            self.buf.push_str(&chunk[1..].replace("\r\n", "\n"));
        } else {
            self.buf.push_str(&chunk.replace("\r\n", "\n"));
        }
        let mut out = Vec::new();
        // SSE 以空行分帧
        while let Some(pos) = self.buf.find("\n\n") {
            let frame: String = self.buf.drain(..pos + 2).collect();
            for line in frame.lines() {
                if let Some(data) = line.strip_prefix("data:") {
                    out.push(data.trim_start().to_string());
                }
            }
        }
        out
    }
}
