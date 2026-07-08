//! fons-bridge:把引擎嵌进任意同步宿主(首要目标 Rivus 的 GPUI)。
//!
//! 结构:`spawn()` 起一个后台线程,线程内跑独立 tokio runtime 与 Agent;
//! 宿主拿到 `EngineHandle`(发消息/取消/关闭)和 `flume::Receiver<UiEvent>`
//! (事件流,同步 `recv`/`try_recv` 或异步 `recv_async` 皆可)。
//! 本 crate 不依赖任何 UI 框架——GPUI 侧只需在自己的 executor 里轮询
//! receiver 并 `cx.notify()`。
//!
//! 取消不走命令队列:引擎忙于 run_turn 时不消费队列,取消必须旁路——
//! `EngineHandle::cancel()` 直接触发共享的 CancellationToken。

use std::sync::{Arc, Mutex};

use fons_core::{AgentEvent, HistorySink, Usage};
use fons_engine::{Agent, AgentConfig, EngineError};
use fons_providers::{AnthropicProvider, OpenAiCompatProvider, Provider};
use fons_tools::{builtin_tools, ToolRegistry};
use tokio_util::sync::CancellationToken;

/// 供应商选择(bridge 层的配置视图;直接持 Provider 实例亦可,见 `spawn_with`)。
pub enum ProviderChoice {
    Anthropic {
        api_key: String,
        base_url: Option<String>,
    },
    OpenAiCompat {
        api_key: String,
        base_url: String,
    },
}

pub struct BridgeConfig {
    pub provider: ProviderChoice,
    pub model: String,
    pub system: Option<String>,
    /// 会话库路径;None 则不持久化。
    pub db_path: Option<std::path::PathBuf>,
    /// 会话标题(建库时用);None 用首条消息前 40 字符。
    pub session_title: Option<String>,
}

/// 发给宿主 UI 的事件(AgentEvent 的宿主视图 + 轮级结果)。
#[derive(Debug, Clone)]
pub enum UiEvent {
    /// 助手文本增量(流式)。
    Delta(String),
    ToolStarted {
        id: String,
        name: String,
    },
    ToolFinished {
        id: String,
        name: String,
        is_error: bool,
    },
    /// 一轮正常结束。
    TurnCompleted {
        usage: Usage,
    },
    /// 当前轮被 cancel() 中断(历史仍合法,可继续)。
    TurnCancelled,
    /// 当前轮失败(网络/API 错误等;引擎存活,可重试)。
    TurnFailed(String),
    /// 引擎线程退出(shutdown 或致命错误),此后不再有事件。
    Closed,
}

enum Command {
    UserMessage(String),
    Shutdown,
}

#[derive(Debug, thiserror::Error)]
pub enum BridgeError {
    #[error("引擎已关闭")]
    Closed,
    #[error("会话库打开失败: {0}")]
    Session(String),
}

/// 引擎句柄:Clone 后可从多处发送;所有方法非阻塞。
#[derive(Clone)]
pub struct EngineHandle {
    cmd_tx: flume::Sender<Command>,
    current_cancel: Arc<Mutex<Option<CancellationToken>>>,
}

impl EngineHandle {
    /// 提交一条用户消息(排队;引擎逐条处理)。
    pub fn send(&self, text: impl Into<String>) -> Result<(), BridgeError> {
        self.cmd_tx
            .send(Command::UserMessage(text.into()))
            .map_err(|_| BridgeError::Closed)
    }

    /// 中断当前轮(旁路命令队列,立即生效;无进行中的轮则为空操作)。
    pub fn cancel(&self) {
        if let Some(token) = self.current_cancel.lock().unwrap().as_ref() {
            token.cancel();
        }
    }

    /// 请求引擎退出(处理完队列中已有消息后)。
    pub fn shutdown(&self) {
        let _ = self.cmd_tx.send(Command::Shutdown);
    }
}

/// 用配置起引擎(生产入口)。
pub fn spawn(config: BridgeConfig) -> Result<(EngineHandle, flume::Receiver<UiEvent>), BridgeError> {
    let provider: Arc<dyn Provider> = match config.provider {
        ProviderChoice::Anthropic { api_key, base_url } => {
            Arc::new(AnthropicProvider::new(api_key, base_url))
        }
        ProviderChoice::OpenAiCompat { api_key, base_url } => {
            Arc::new(OpenAiCompatProvider::new(api_key, base_url))
        }
    };
    let agent_config = AgentConfig {
        model: config.model,
        system: config.system,
        ..Default::default()
    };
    // 会话落地:建库失败在 spawn 时报错(而非静默不存)
    let sink: Option<Arc<dyn HistorySink>> = match &config.db_path {
        Some(path) => {
            let store = fons_session::SessionStore::open(path)
                .map_err(|e| BridgeError::Session(e.to_string()))?;
            let title = config.session_title.as_deref().unwrap_or("Rivus 会话");
            let sid = store
                .create_session(title)
                .map_err(|e| BridgeError::Session(e.to_string()))?;
            Some(Arc::new(fons_session::SqliteSink::new(
                Arc::new(store),
                sid,
            )))
        }
        None => None,
    };
    Ok(spawn_with(provider, ToolRegistry::new(builtin_tools()), agent_config, sink))
}

/// 用现成组件起引擎(测试/自定义装配入口)。
pub fn spawn_with(
    provider: Arc<dyn Provider>,
    tools: ToolRegistry,
    config: AgentConfig,
    sink: Option<Arc<dyn HistorySink>>,
) -> (EngineHandle, flume::Receiver<UiEvent>) {
    let (cmd_tx, cmd_rx) = flume::unbounded::<Command>();
    let (event_tx, event_rx) = flume::unbounded::<UiEvent>();
    let current_cancel: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));
    let cancel_slot = current_cancel.clone();

    std::thread::Builder::new()
        .name("fons-engine".to_string())
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()
                .expect("fons-bridge: tokio runtime 创建失败");
            rt.block_on(async move {
                let mut agent = Agent::new(provider, tools, config);
                if let Some(sink) = sink {
                    agent = agent.with_sink(sink);
                }
                while let Ok(cmd) = cmd_rx.recv_async().await {
                    match cmd {
                        Command::Shutdown => break,
                        Command::UserMessage(text) => {
                            let token = CancellationToken::new();
                            *cancel_slot.lock().unwrap() = Some(token.clone());
                            let mut on_event = |ev: AgentEvent| {
                                let ui = match ev {
                                    AgentEvent::TextDelta(t) => UiEvent::Delta(t),
                                    AgentEvent::ToolStarted { id, name } => {
                                        UiEvent::ToolStarted { id, name }
                                    }
                                    AgentEvent::ToolFinished { id, name, is_error } => {
                                        UiEvent::ToolFinished { id, name, is_error }
                                    }
                                    AgentEvent::TurnCompleted { usage } => {
                                        UiEvent::TurnCompleted { usage }
                                    }
                                    AgentEvent::Error(e) => UiEvent::TurnFailed(e),
                                };
                                let _ = event_tx.send(ui);
                            };
                            let result = agent.run_turn(&text, &token, &mut on_event).await;
                            *cancel_slot.lock().unwrap() = None;
                            match result {
                                // TurnCompleted 已在事件回调里发出
                                Ok(_) => {}
                                Err(EngineError::Cancelled) => {
                                    let _ = event_tx.send(UiEvent::TurnCancelled);
                                }
                                Err(e) => {
                                    let _ = event_tx.send(UiEvent::TurnFailed(e.to_string()));
                                }
                            }
                        }
                    }
                }
                let _ = event_tx.send(UiEvent::Closed);
            });
        })
        .expect("fons-bridge: 引擎线程创建失败");

    (
        EngineHandle {
            cmd_tx,
            current_cancel,
        },
        event_rx,
    )
}
