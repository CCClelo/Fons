//! 工具的对外描述(给 LLM 看的 schema)。

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema(object)。后续接 schemars 从参数类型自动生成,
    /// 保证 schema 与实现零漂移。
    pub input_schema: serde_json::Value,
}
