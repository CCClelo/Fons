//! 文件读写工具。读带行号(便于模型引用),写自动建父目录。

use async_trait::async_trait;
use fons_core::ToolSpec;
use serde::Deserialize;
use serde_json::json;

use crate::{truncate_output, Tool, ToolError};

pub struct ReadFileTool;

#[derive(Deserialize)]
struct ReadArgs {
    path: String,
    /// 起始行(1 基,默认文件头)
    #[serde(default)]
    offset: Option<usize>,
    /// 最多读取行数(默认 2000)
    #[serde(default)]
    limit: Option<usize>,
}

#[async_trait]
impl Tool for ReadFileTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "read_file".to_string(),
            description: "读取文本文件内容,带行号。大文件可用 offset/limit 分段。".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "offset": {"type": "integer", "description": "起始行号(1 基)"},
                    "limit": {"type": "integer", "description": "最多读取行数,默认 2000"}
                },
                "required": ["path"]
            }),
        }
    }

    fn read_only(&self) -> bool {
        true
    }

    async fn invoke(&self, input: serde_json::Value) -> Result<String, ToolError> {
        let args: ReadArgs =
            serde_json::from_value(input).map_err(|e| ToolError::BadArgs(e.to_string()))?;
        let text = tokio::fs::read_to_string(&args.path)
            .await
            .map_err(|e| ToolError::Failed(format!("读取 {} 失败: {e}", args.path)))?;
        let start = args.offset.unwrap_or(1).max(1);
        let limit = args.limit.unwrap_or(2000);
        let body: String = text
            .lines()
            .enumerate()
            .skip(start - 1)
            .take(limit)
            .map(|(i, l)| format!("{:>6}\t{l}\n", i + 1))
            .collect();
        Ok(truncate_output(if body.is_empty() {
            "(空文件或超出范围)".to_string()
        } else {
            body
        }))
    }
}

pub struct WriteFileTool;

#[derive(Deserialize)]
struct WriteArgs {
    path: String,
    content: String,
}

#[async_trait]
impl Tool for WriteFileTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "write_file".to_string(),
            description: "把内容写入文件(整文件覆盖,自动创建父目录)。".to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径"},
                    "content": {"type": "string", "description": "完整文件内容"}
                },
                "required": ["path", "content"]
            }),
        }
    }

    async fn invoke(&self, input: serde_json::Value) -> Result<String, ToolError> {
        let args: WriteArgs =
            serde_json::from_value(input).map_err(|e| ToolError::BadArgs(e.to_string()))?;
        if let Some(parent) = std::path::Path::new(&args.path).parent() {
            if !parent.as_os_str().is_empty() {
                tokio::fs::create_dir_all(parent)
                    .await
                    .map_err(|e| ToolError::Failed(format!("创建目录失败: {e}")))?;
            }
        }
        tokio::fs::write(&args.path, &args.content)
            .await
            .map_err(|e| ToolError::Failed(format!("写入 {} 失败: {e}", args.path)))?;
        Ok(format!("已写入 {}({} 字节)", args.path, args.content.len()))
    }
}
