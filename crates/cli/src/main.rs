//! fons CLI:最薄验收壳(正式前端是 Rivus)。
//! stdin 一行一问,事件实时打印,Ctrl+C / 空行 exit 退出。

use std::io::{BufRead, Write as _};
use std::sync::Arc;

use clap::Parser;
use fons_core::AgentEvent;
use fons_engine::{Agent, AgentConfig};
use fons_providers::{AnthropicProvider, OpenAiCompatProvider, Provider};
use fons_tools::{builtin_tools, ToolRegistry};

#[derive(Parser)]
#[command(name = "fons", about = "Fons — Rivus 的 Agent 引擎 · CLI 验收壳")]
struct Args {
    /// 供应商协议:anthropic | openai(OpenAI Chat Completions 兼容)
    #[arg(long, default_value = "anthropic")]
    provider: String,
    /// 模型 ID
    #[arg(long, default_value = "claude-sonnet-5")]
    model: String,
    /// API Key(默认读环境变量)
    #[arg(long, env = "FONS_API_KEY", hide_env_values = true)]
    api_key: String,
    /// 端点覆盖(代理/中转);openai 协议默认 https://api.openai.com
    #[arg(long, env = "FONS_BASE_URL")]
    base_url: Option<String>,
    /// 系统提示
    #[arg(long)]
    system: Option<String>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "warn".into()),
        )
        .init();
    let args = Args::parse();

    let provider: Arc<dyn Provider> = match args.provider.as_str() {
        "anthropic" => Arc::new(AnthropicProvider::new(args.api_key, args.base_url)),
        "openai" => Arc::new(OpenAiCompatProvider::new(
            args.api_key,
            args.base_url
                .unwrap_or_else(|| "https://api.openai.com".to_string()),
        )),
        other => anyhow::bail!("未知供应商协议: {other}(可选 anthropic | openai)"),
    };
    let mut agent = Agent::new(
        provider,
        ToolRegistry::new(builtin_tools()),
        AgentConfig {
            model: args.model,
            system: args.system,
            ..Default::default()
        },
    );

    println!("fons M1 · 输入内容开始对话,exit 退出");
    let stdin = std::io::stdin();
    loop {
        print!("> ");
        std::io::stdout().flush()?;
        let Some(line) = stdin.lock().lines().next() else {
            break;
        };
        let line = line?;
        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if input == "exit" {
            break;
        }

        let mut on_event = |ev: AgentEvent| match ev {
            AgentEvent::TextDelta(t) => println!("{t}"),
            AgentEvent::ToolStarted { name, .. } => println!("[工具] {name} …"),
            AgentEvent::ToolFinished { name, is_error, .. } => {
                println!("[工具] {name} {}", if is_error { "失败" } else { "完成" })
            }
            AgentEvent::TurnCompleted { usage } => println!(
                "—— 本轮完成(in {} / out {} tokens)",
                usage.input_tokens, usage.output_tokens
            ),
            AgentEvent::Error(e) => eprintln!("[错误] {e}"),
        };
        if let Err(e) = agent.run_turn(input, &mut on_event).await {
            eprintln!("[错误] {e}");
        }
    }
    Ok(())
}
