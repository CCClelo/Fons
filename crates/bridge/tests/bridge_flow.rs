//! bridge 集成测试:用 Mock provider/工具走通 发送→工具循环→事件流,
//! 以及取消与关闭路径(无网络)。

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use fons_bridge::{spawn_with, UiEvent};
use fons_core::{ContentBlock, Message, Role, StopReason, ToolSpec, Usage};
use fons_engine::AgentConfig;
use fons_providers::{Capabilities, ChatRequest, ChatResponse, Provider, ProviderError};
use fons_tools::{Tool, ToolError, ToolRegistry};

/// 第 1 次调用发起 echo 工具调用,第 2 次直接回文本收尾。
struct MockProvider {
    calls: AtomicUsize,
    /// 每次调用前挂起的时长(测取消用)。
    delay: Duration,
}

#[async_trait]
impl Provider for MockProvider {
    fn name(&self) -> &'static str {
        "mock"
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            tools: true,
            streaming: false,
        }
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ChatResponse, ProviderError> {
        tokio::time::sleep(self.delay).await;
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        Ok(if n == 0 {
            ChatResponse {
                message: Message {
                    role: Role::Assistant,
                    content: vec![ContentBlock::ToolUse {
                        id: "call-1".to_string(),
                        name: "echo".to_string(),
                        input: serde_json::json!({"text": "你好"}),
                    }],
                },
                stop_reason: StopReason::ToolUse,
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                },
            }
        } else {
            ChatResponse {
                message: Message {
                    role: Role::Assistant,
                    content: vec![ContentBlock::Text {
                        text: "完成".to_string(),
                    }],
                },
                stop_reason: StopReason::EndTurn,
                usage: Usage {
                    input_tokens: 20,
                    output_tokens: 3,
                },
            }
        })
    }
}

struct EchoTool;

#[async_trait]
impl Tool for EchoTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "echo".to_string(),
            description: "回显".to_string(),
            input_schema: serde_json::json!({"type": "object"}),
        }
    }
    async fn invoke(&self, input: serde_json::Value) -> Result<String, ToolError> {
        Ok(input["text"].as_str().unwrap_or("").to_string())
    }
}

fn recv_until(
    rx: &flume::Receiver<UiEvent>,
    pred: impl Fn(&UiEvent) -> bool,
) -> Vec<UiEvent> {
    let mut seen = Vec::new();
    loop {
        let ev = rx
            .recv_timeout(Duration::from_secs(5))
            .expect("等事件超时");
        let done = pred(&ev);
        seen.push(ev);
        if done {
            return seen;
        }
    }
}

#[test]
fn tool_loop_event_flow() {
    let (handle, rx) = spawn_with(
        Arc::new(MockProvider {
            calls: AtomicUsize::new(0),
            delay: Duration::ZERO,
        }),
        ToolRegistry::new(vec![Arc::new(EchoTool)]),
        AgentConfig::default(),
        None,
    );
    handle.send("测试").unwrap();
    let events = recv_until(&rx, |ev| matches!(ev, UiEvent::TurnCompleted { .. }));

    assert!(events
        .iter()
        .any(|e| matches!(e, UiEvent::ToolStarted { name, .. } if name == "echo")));
    assert!(events
        .iter()
        .any(|e| matches!(e, UiEvent::ToolFinished { is_error: false, .. })));
    assert!(events
        .iter()
        .any(|e| matches!(e, UiEvent::Delta(t) if t == "完成")));
    // usage 跨迭代累计:10+20 / 5+3
    assert!(events.iter().any(|e| matches!(
        e,
        UiEvent::TurnCompleted { usage } if usage.input_tokens == 30 && usage.output_tokens == 8
    )));

    handle.shutdown();
    let tail = recv_until(&rx, |ev| matches!(ev, UiEvent::Closed));
    assert!(matches!(tail.last(), Some(UiEvent::Closed)));
}

#[test]
fn cancel_interrupts_turn() {
    let (handle, rx) = spawn_with(
        Arc::new(MockProvider {
            calls: AtomicUsize::new(0),
            delay: Duration::from_secs(30), // 卡在 LLM 调用上,等着被取消
        }),
        ToolRegistry::new(vec![Arc::new(EchoTool)]),
        AgentConfig::default(),
        None,
    );
    handle.send("会被取消的问题").unwrap();
    std::thread::sleep(Duration::from_millis(300)); // 等引擎进入 run_turn
    handle.cancel();
    let events = recv_until(&rx, |ev| matches!(ev, UiEvent::TurnCancelled));
    assert!(matches!(events.last(), Some(UiEvent::TurnCancelled)));

    // 取消后引擎仍存活,能继续处理新消息(MockProvider 第二次调用仍带 30s 延迟,
    // 这里只验证 send 不报错、引擎未死)
    handle.send("下一问").unwrap();
    handle.cancel();
    handle.shutdown();
}
