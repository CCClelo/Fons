//! terminal 工具:执行 shell 命令(Windows 走 cmd /C,其余 sh -c)。
//! 超时强杀(kill_on_drop),stdout/stderr 合并上报,超长截断。

use async_trait::async_trait;
use fons_core::ToolSpec;
use serde::Deserialize;
use serde_json::json;

use crate::{truncate_output, Tool, ToolError};

const DEFAULT_TIMEOUT_SECS: u64 = 120;
const MAX_TIMEOUT_SECS: u64 = 600;

pub struct TerminalTool;

#[derive(Deserialize)]
struct Args {
    command: String,
    #[serde(default)]
    cwd: Option<String>,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

#[async_trait]
impl Tool for TerminalTool {
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "terminal".to_string(),
            description: "在本机 shell 中执行命令,返回退出码与输出。适合列目录、跑构建、调用其它命令行工具。"
                .to_string(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "要执行的 shell 命令"},
                    "cwd": {"type": "string", "description": "工作目录(默认当前目录)"},
                    "timeout_secs": {"type": "integer", "description": "超时秒数,默认 120,上限 600"}
                },
                "required": ["command"]
            }),
        }
    }

    async fn invoke(&self, input: serde_json::Value) -> Result<String, ToolError> {
        let args: Args =
            serde_json::from_value(input).map_err(|e| ToolError::BadArgs(e.to_string()))?;
        let timeout = args
            .timeout_secs
            .unwrap_or(DEFAULT_TIMEOUT_SECS)
            .min(MAX_TIMEOUT_SECS);

        #[cfg(windows)]
        let mut cmd = {
            let mut c = tokio::process::Command::new("cmd");
            c.arg("/C").arg(&args.command);
            c
        };
        #[cfg(not(windows))]
        let mut cmd = {
            let mut c = tokio::process::Command::new("sh");
            c.arg("-c").arg(&args.command);
            c
        };
        if let Some(cwd) = &args.cwd {
            cmd.current_dir(cwd);
        }
        cmd.kill_on_drop(true);

        let out = tokio::time::timeout(std::time::Duration::from_secs(timeout), cmd.output())
            .await
            .map_err(|_| ToolError::Failed(format!("命令超时({timeout}s)已终止")))?
            .map_err(|e| ToolError::Failed(format!("启动失败: {e}")))?;

        let mut report = format!("exit code: {}\n", out.status.code().unwrap_or(-1));
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if !stdout.trim().is_empty() {
            report.push_str("--- stdout ---\n");
            report.push_str(&stdout);
        }
        if !stderr.trim().is_empty() {
            report.push_str("--- stderr ---\n");
            report.push_str(&stderr);
        }
        Ok(truncate_output(report))
    }
}
