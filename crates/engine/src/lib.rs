//! fons-engine:编排循环。
//!
//! 对标 Python 版 conversation_loop.run_conversation,但:
//! - 消息不变量由追加接口保证,没有运行时"序列修复";
//! - 厂商差异被 Provider trait 隔离,循环里没有任何厂商特判;
//! - 对外只发 AgentEvent,前端(CLI / Rivus)订阅渲染。
//!
//! M1:非流式、工具顺序执行、内存历史。
//! M2:工具三件套 + 只读并发;M3:流式 + 中断 + 会话持久化。

use std::sync::Arc;

use fons_core::{AgentEvent, ContentBlock, Message, Role, StopReason, Usage};
use fons_providers::{ChatRequest, Provider, ProviderError};
use fons_tools::ToolRegistry;

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Provider(#[from] ProviderError),
    #[error("迭代预算耗尽({0} 轮),已中止")]
    BudgetExhausted(usize),
}

pub struct AgentConfig {
    pub model: String,
    pub system: Option<String>,
    pub max_tokens: u32,
    /// 单次用户输入允许的最大"LLM 调用次数"(工具循环上限),防失控。
    pub max_iterations: usize,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            model: "claude-sonnet-5".to_string(),
            system: None,
            max_tokens: 4096,
            max_iterations: 24,
        }
    }
}

pub struct Agent {
    provider: Arc<dyn Provider>,
    tools: ToolRegistry,
    config: AgentConfig,
    history: Vec<Message>,
}

impl Agent {
    pub fn new(provider: Arc<dyn Provider>, tools: ToolRegistry, config: AgentConfig) -> Self {
        Self {
            provider,
            tools,
            config,
            history: Vec::new(),
        }
    }

    pub fn history(&self) -> &[Message] {
        &self.history
    }

    /// 跑一轮完整对话:用户输入 → (LLM ⇄ 工具)* → 最终文本。
    /// 过程事件经 on_event 实时上报;返回最终助手文本。
    pub async fn run_turn(
        &mut self,
        user_text: &str,
        on_event: &mut dyn FnMut(AgentEvent),
    ) -> Result<String, EngineError> {
        self.history.push(Message::user_text(user_text));
        let mut total_usage = Usage::default();

        for _ in 0..self.config.max_iterations {
            let resp = self
                .provider
                .chat(ChatRequest {
                    model: self.config.model.clone(),
                    system: self.config.system.clone(),
                    messages: self.history.clone(),
                    tools: self.tools.specs(),
                    max_tokens: self.config.max_tokens,
                })
                .await?;

            total_usage.input_tokens += resp.usage.input_tokens;
            total_usage.output_tokens += resp.usage.output_tokens;

            let text = resp.message.plain_text();
            if !text.is_empty() {
                on_event(AgentEvent::TextDelta(text.clone()));
            }
            // 先取出本轮工具调用,再把 assistant 消息入史(借用期短)
            let tool_uses: Vec<(String, String, serde_json::Value)> = resp
                .message
                .tool_uses()
                .into_iter()
                .map(|(id, name, input)| (id.to_string(), name.to_string(), input.clone()))
                .collect();
            self.history.push(resp.message);

            if resp.stop_reason != StopReason::ToolUse || tool_uses.is_empty() {
                on_event(AgentEvent::TurnCompleted { usage: total_usage });
                return Ok(text);
            }

            // 工具执行:全部只读则并发(结果按原顺序回填),否则顺序执行。
            // 错误也是结果:回填 is_error 让模型自行纠偏,循环不中断。
            let all_read_only = tool_uses
                .iter()
                .all(|(_, name, _)| self.tools.get(name).is_some_and(|t| t.read_only()));

            let mut results = Vec::with_capacity(tool_uses.len());
            if all_read_only && tool_uses.len() > 1 {
                for (id, name, _) in &tool_uses {
                    on_event(AgentEvent::ToolStarted {
                        id: id.clone(),
                        name: name.clone(),
                    });
                }
                let futs = tool_uses.iter().map(|(_, name, input)| {
                    // all_read_only 已保证注册表命中
                    let tool = self.tools.get(name).unwrap().clone();
                    let input = input.clone();
                    async move {
                        match tool.invoke(input).await {
                            Ok(out) => (out, false),
                            Err(e) => (e.to_string(), true),
                        }
                    }
                });
                let outputs = futures::future::join_all(futs).await;
                for ((id, name, _), (content, is_error)) in tool_uses.into_iter().zip(outputs) {
                    on_event(AgentEvent::ToolFinished {
                        id: id.clone(),
                        name,
                        is_error,
                    });
                    results.push(ContentBlock::ToolResult {
                        tool_use_id: id,
                        content,
                        is_error,
                    });
                }
            } else {
                for (id, name, input) in tool_uses {
                    on_event(AgentEvent::ToolStarted {
                        id: id.clone(),
                        name: name.clone(),
                    });
                    let (content, is_error) = match self.tools.get(&name) {
                        Some(tool) => match tool.invoke(input).await {
                            Ok(out) => (out, false),
                            Err(e) => (e.to_string(), true),
                        },
                        None => (format!("未知工具: {name}"), true),
                    };
                    on_event(AgentEvent::ToolFinished {
                        id: id.clone(),
                        name,
                        is_error,
                    });
                    results.push(ContentBlock::ToolResult {
                        tool_use_id: id,
                        content,
                        is_error,
                    });
                }
            }
            self.history.push(Message {
                role: Role::User,
                content: results,
            });
        }

        on_event(AgentEvent::Error("迭代预算耗尽".to_string()));
        Err(EngineError::BudgetExhausted(self.config.max_iterations))
    }
}
