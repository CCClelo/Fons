//! fons-core:全 workspace 共享的领域类型。
//!
//! 设计原则(对照 Python 版 Hermes 的教训):
//! - 消息/工具调用是强类型的,非法状态不可表示——不需要运行时
//!   `repair_message_sequence` 这类补丁;
//! - 本 crate 零 I/O、零异步,只有数据与不变量,谁都能依赖它。

pub mod event;
pub mod message;
pub mod sink;
pub mod tool;

pub use event::AgentEvent;
pub use message::{ContentBlock, Message, Role, StopReason, Usage};
pub use sink::HistorySink;
pub use tool::ToolSpec;
