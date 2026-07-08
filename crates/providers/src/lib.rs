//! fons-providers:LLM 供应商抽象与实现。
//!
//! 对照 Python 版 Hermes 的教训:厂商差异(kimi/qwen/deepseek 特判)
//! 不进编排核心——全部封在各 Provider 实现内部,engine 只面向
//! `Provider` trait 与中立消息模型。

mod anthropic;
mod openai_compat;
mod provider;

pub use anthropic::AnthropicProvider;
pub use openai_compat::OpenAiCompatProvider;
pub use provider::{Capabilities, ChatRequest, ChatResponse, Provider, ProviderError};
