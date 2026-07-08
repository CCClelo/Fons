//! 引擎对外的事件流:前端(CLI / Rivus GPUI)只订阅这些事件渲染,
//! 不触碰引擎内部状态。M3 接流式后 TextDelta 才会高频出现;
//! M1/M2 阶段整段文本也以事件形式发出,接口先定死。

use crate::message::Usage;

#[derive(Debug, Clone)]
pub enum AgentEvent {
    /// 助手文本增量(流式)或整段(非流式)。
    TextDelta(String),
    /// 一次工具调用开始执行。
    ToolStarted { id: String, name: String },
    /// 工具执行结束(含错误——错误也是结果,回填给模型)。
    ToolFinished { id: String, name: String, is_error: bool },
    /// 一轮对话结束(模型不再要求调工具)。
    TurnCompleted { usage: Usage },
    /// 不可恢复错误,本轮终止。
    Error(String),
}
