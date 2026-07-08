//! fons-tools:工具 trait 与显式注册表。
//!
//! 对照 Python 版 Hermes 的教训:不用 import 副作用自注册(那边还得
//! AST 静态分析猜哪些模块可以 import)——这里 `builtin_tools()` 一个
//! 函数列全,编译期可见、可测试。M2 加入终端/文件/搜索三件套。

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use fons_core::ToolSpec;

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
            assert!(
                map.insert(name.clone(), t).is_none(),
                "工具重名: {name}"
            );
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

/// 内置工具清单(M1 为空;M2 加入 terminal / read_file / write_file / grep)。
pub fn builtin_tools() -> Vec<Arc<dyn Tool>> {
    vec![]
}
