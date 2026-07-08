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
    /// 非流式单次补全。流式接口 M3 加入(`stream_chat`),届时本方法保留
    /// 作为简单场景与不支持流式厂商的回退。
    async fn chat(&self, req: ChatRequest) -> Result<ChatResponse, ProviderError>;
}
