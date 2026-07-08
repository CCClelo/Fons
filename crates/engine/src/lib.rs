//! fons-engine:编排循环。
//!
//! 对标 Python 版 conversation_loop.run_conversation,但:
//! - 消息不变量由追加接口保证,没有运行时"序列修复";
//! - 厂商差异被 Provider trait 隔离,循环里没有任何厂商特判;
//! - 对外只发 AgentEvent,前端(CLI / Rivus)订阅渲染;
//! - 取消是一等公民(CancellationToken):LLM 流与工具执行随时可中断,
//!   中断时为未完成的工具调用补"用户中断"结果,历史仍是合法序列。

use std::sync::Arc;

use fons_core::{AgentEvent, ContentBlock, HistorySink, Message, Role, StopReason, Usage};
use fons_providers::{ChatRequest, ChatResponse, Provider, ProviderError};
use fons_tools::ToolRegistry;
use tokio_util::sync::CancellationToken;

#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Provider(#[from] ProviderError),
    #[error("迭代预算耗尽({0} 轮),已中止")]
    BudgetExhausted(usize),
    #[error("已被用户中断")]
    Cancelled,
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
    sink: Option<Arc<dyn HistorySink>>,
}

impl Agent {
    pub fn new(provider: Arc<dyn Provider>, tools: ToolRegistry, config: AgentConfig) -> Self {
        Self {
            provider,
            tools,
            config,
            history: Vec::new(),
            sink: None,
        }
    }

    /// 挂历史落地器:此后每条入史消息实时持久化。
    pub fn with_sink(mut self, sink: Arc<dyn HistorySink>) -> Self {
        self.sink = Some(sink);
        self
    }

    /// 恢复历史(如从 fons-session 加载旧会话)。只入内存,不回写 sink。
    pub fn load_history(&mut self, messages: Vec<Message>) {
        self.history = messages;
    }

    pub fn history(&self) -> &[Message] {
        &self.history
    }

    /// 入史 + 落地(sink 失败由实现方消化,不影响对话)。
    fn push_history(&mut self, msg: Message) {
        if let Some(sink) = &self.sink {
            sink.append(&msg);
        }
        self.history.push(msg);
    }

    /// LLM 调用:流式增量实时上报,支持取消。
    async fn call_llm(
        &self,
        cancel: &CancellationToken,
        on_event: &mut dyn FnMut(AgentEvent),
    ) -> Result<ChatResponse, EngineError> {
        let req = ChatRequest {
            model: self.config.model.clone(),
            system: self.config.system.clone(),
            messages: self.history.clone(),
            tools: self.tools.specs(),
            max_tokens: self.config.max_tokens,
        };
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let fut = self.provider.chat_stream(req, tx);
        tokio::pin!(fut);
        let mut rx_open = true;
        loop {
            tokio::select! {
                biased;
                _ = cancel.cancelled() => return Err(EngineError::Cancelled),
                maybe = rx.recv(), if rx_open => match maybe {
                    Some(delta) => on_event(AgentEvent::TextDelta(delta)),
                    None => rx_open = false,
                },
                resp = &mut fut => {
                    // 补发通道里残留的增量再返回
                    while let Ok(delta) = rx.try_recv() {
                        on_event(AgentEvent::TextDelta(delta));
                    }
                    return Ok(resp?);
                }
            }
        }
    }

    /// 跑一轮完整对话:用户输入 → (LLM ⇄ 工具)* → 最终文本。
    /// 过程事件经 on_event 实时上报;返回最终助手文本。
    pub async fn run_turn(
        &mut self,
        user_text: &str,
        cancel: &CancellationToken,
        on_event: &mut dyn FnMut(AgentEvent),
    ) -> Result<String, EngineError> {
        self.push_history(Message::user_text(user_text));
        let mut total_usage = Usage::default();

        for _ in 0..self.config.max_iterations {
            let resp = self.call_llm(cancel, on_event).await?;

            total_usage.input_tokens += resp.usage.input_tokens;
            total_usage.output_tokens += resp.usage.output_tokens;

            let text = resp.message.plain_text();
            let tool_uses: Vec<(String, String, serde_json::Value)> = resp
                .message
                .tool_uses()
                .into_iter()
                .map(|(id, name, input)| (id.to_string(), name.to_string(), input.clone()))
                .collect();
            self.push_history(resp.message);

            if resp.stop_reason != StopReason::ToolUse || tool_uses.is_empty() {
                on_event(AgentEvent::TurnCompleted { usage: total_usage });
                return Ok(text);
            }

            // 工具执行:全部只读则并发(结果按原序回填),否则顺序执行;
            // 错误也是结果:回填 is_error 让模型自行纠偏,循环不中断;
            // 被取消时为所有未完成调用补"用户中断"结果,保证历史序列合法。
            let all_read_only = tool_uses
                .iter()
                .all(|(_, name, _)| self.tools.get(name).is_some_and(|t| t.read_only()));

            let mut results = Vec::with_capacity(tool_uses.len());
            let mut cancelled = false;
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
                let outputs = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {
                        cancelled = true;
                        Vec::new()
                    }
                    outs = futures::future::join_all(futs) => outs,
                };
                for (i, (id, name, _)) in tool_uses.into_iter().enumerate() {
                    let (content, is_error) = outputs
                        .get(i)
                        .cloned()
                        .unwrap_or_else(|| ("用户中断".to_string(), true));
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
                    let (content, is_error) = if cancelled {
                        ("用户中断".to_string(), true)
                    } else {
                        match self.tools.get(&name) {
                            Some(tool) => tokio::select! {
                                biased;
                                _ = cancel.cancelled() => {
                                    cancelled = true;
                                    ("用户中断".to_string(), true)
                                }
                                r = tool.invoke(input) => match r {
                                    Ok(out) => (out, false),
                                    Err(e) => (e.to_string(), true),
                                },
                            },
                            None => (format!("未知工具: {name}"), true),
                        }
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
            self.push_history(Message {
                role: Role::User,
                content: results,
            });
            if cancelled {
                return Err(EngineError::Cancelled);
            }
        }

        on_event(AgentEvent::Error("迭代预算耗尽".to_string()));
        Err(EngineError::BudgetExhausted(self.config.max_iterations))
    }
}
