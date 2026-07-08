//! 会话历史落地接口:engine 每追加一条消息就调用一次。
//! 放在 core 层解耦——engine 不依赖具体存储,fons-session 提供 SQLite 实现,
//! Rivus 将来也可挂自己的实现。

use crate::message::Message;

pub trait HistorySink: Send + Sync {
    /// 追加一条消息。实现方自行处理错误(记日志/降级),不得让对话轮失败——
    /// 持久化故障不应打断正在进行的推理。
    fn append(&self, message: &Message);
}
