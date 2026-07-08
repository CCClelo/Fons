//! grep 工具:目录内容正则搜索(尊重 .gitignore,基于 ignore + regex,
//! 与 ripgrep 同源生态)。CPU 密集,丢进 spawn_blocking 不占异步线程。

use async_trait::async_trait;
use fons_core::ToolSpec;
use serde::Deserialize;
use serde_json::json;

use crate::{truncate_output, Tool, ToolError};

pub struct GrepTool;

#[derive(Deserialize)]
struct Args {
    pattern: String,
    #[serde(default)]
    path: Option<String>,
    /// 最多返回多少条命中(默认 200)
    #[serde(default)]
    max_results: Option<usize>,
}

#[async_trait]
impl Tool for GrepTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "grep".to_string(),
            description: "在目录中按正则搜索文件内容,返回 路径:行号:内容。自动跳过 .gitignore 忽略项与二进制文件。"
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Rust 正则表达式"},
                    "path": {"type": "string", "description": "搜索根目录(默认当前目录)"},
                    "max_results": {"type": "integer", "description": "最多返回条数,默认 200"}
                },
                "required": ["pattern"]
            }),
        }
    }

    fn read_only(&self) -> bool {
        true
    }

    async fn invoke(&self, input: serde_json::Value) -> Result<String, ToolError> {
        let args: Args =
            serde_json::from_value(input).map_err(|e| ToolError::BadArgs(e.to_string()))?;
        let re = regex::Regex::new(&args.pattern)
            .map_err(|e| ToolError::BadArgs(format!("正则无效: {e}")))?;
        let root = args.path.unwrap_or_else(|| ".".to_string());
        let cap = args.max_results.unwrap_or(200);

        let result = tokio::task::spawn_blocking(move || {
            let mut hits = Vec::new();
            for entry in ignore::WalkBuilder::new(&root).build().flatten() {
                if hits.len() >= cap {
                    break;
                }
                if !entry.file_type().is_some_and(|t| t.is_file()) {
                    continue;
                }
                // 非 UTF-8(多为二进制)直接跳过
                let Ok(text) = std::fs::read_to_string(entry.path()) else {
                    continue;
                };
                for (i, line) in text.lines().enumerate() {
                    if re.is_match(line) {
                        hits.push(format!(
                            "{}:{}:{}",
                            entry.path().display(),
                            i + 1,
                            line.trim()
                        ));
                        if hits.len() >= cap {
                            break;
                        }
                    }
                }
            }
            hits
        })
        .await
        .map_err(|e| ToolError::Failed(format!("搜索任务失败: {e}")))?;

        Ok(truncate_output(if result.is_empty() {
            "无命中".to_string()
        } else {
            result.join("\n")
        }))
    }
}
