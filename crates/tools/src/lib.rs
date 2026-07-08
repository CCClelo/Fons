//! fons-tools:工具 trait 与显式注册表。
//!
//! 对照 Python 版 Hermes 的教训:不用 import 副作用自注册(那边还得
//! AST 静态分析猜哪些模块可以 import)——这里 `builtin_tools()` 一个
//! 函数列全,编译期可见、可测试。

mod fs;
mod search;
mod terminal;

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use fons_core::ToolSpec;

pub use fs::{ReadFileTool, WriteFileTool};
pub use search::GrepTool;
pub use terminal::TerminalTool;

/// 工具输出统一截断上限(字符):防单次结果撑爆上下文。
const MAX_OUTPUT_CHARS: usize = 30_000;

/// 超长输出截断并注明(按字符截,避免切碎 UTF-8)。
pub(crate) fn truncate_output(s: String) -> String {
    let total = s.chars().count();
    if total <= MAX_OUTPUT_CHARS {
        return s;
    }
    let head: String = s.chars().take(MAX_OUTPUT_CHARS).collect();
    format!("{head}\n…(输出过长已截断,共 {total} 字符)")
}

#[derive(Debug, thiserror::Error)]
pub enum ToolError {
    #[error("参数不合法: {0}")]
    BadArgs(String),
    #[error("执行失败: {0}")]
    Failed(String),
}

#[async_trait]
pub trait Tool: Send + Sync {
    fn spec(&self) -> ToolSpec;
    /// 只读工具可安全并发执行(engine 据此分组,对齐 Hermes 的并发判定)。
    fn read_only(&self) -> bool {
        false
    }
    async fn invoke(&self, input: serde_json::Value) -> Result<String, ToolError>;
}

#[derive(Default)]
pub struct ToolRegistry {
    map: HashMap<String, Arc<dyn Tool>>,
}

impl ToolRegistry {
    pub fn new(tools: Vec<Arc<dyn Tool>>) -> Self {
        let mut map = HashMap::new();
        for t in tools {
            let name = t.spec().name;
            // 重名是编程错误,启动即炸,不留运行时歧义
            assert!(map.insert(name.clone(), t).is_none(), "工具重名: {name}");
        }
        Self { map }
    }

    pub fn specs(&self) -> Vec<ToolSpec> {
        self.map.values().map(|t| t.spec()).collect()
    }

    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.map.get(name)
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// 内置工具清单:终端 / 文件读 / 文件写 / 内容搜索。
pub fn builtin_tools() -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(TerminalTool),
        Arc::new(ReadFileTool),
        Arc::new(WriteFileTool),
        Arc::new(GrepTool),
    ]
}
