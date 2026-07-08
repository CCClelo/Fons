//! fons CLI:最薄验收壳(正式前端是 Rivus)。
//! stdin 一行一问,事件实时打印(流式增量原样输出);
//! 回答期间 Ctrl+C 中断当前轮(不退出);exit 退出。
//! 会话默认落 SQLite(FONS_HOME 或 ~/.fons),--session 恢复旧会话。

use std::io::{BufRead, Write as _};
use std::sync::Arc;

use clap::Parser;
use fons_core::AgentEvent;
use fons_engine::{Agent, AgentConfig, EngineError};
use fons_providers::{AnthropicProvider, OpenAiCompatProvider, Provider};
use fons_session::{SessionStore, SqliteSink};
use fons_tools::{builtin_tools, ToolRegistry};
use tokio_util::sync::CancellationToken;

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
    /// 恢复指定会话(id 见 --list-sessions)
    #[arg(long)]
    session: Option<i64>,
    /// 列出历史会话后退出
    #[arg(long)]
    list_sessions: bool,
    /// 不持久化本次会话
    #[arg(long)]
    no_save: bool,
}

/// 会话库路径:$FONS_HOME/sessions.db,缺省 ~/.fons/sessions.db。
fn db_path() -> std::path::PathBuf {
    let home = std::env::var("FONS_HOME").unwrap_or_else(|_| {
        let user_home = std::env::var("USERPROFILE")
            .or_else(|_| std::env::var("HOME"))
            .unwrap_or_else(|_| ".".to_string());
        format!("{user_home}/.fons")
    });
    std::path::PathBuf::from(home).join("sessions.db")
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

    let store = Arc::new(SessionStore::open(db_path())?);
    if args.list_sessions {
        for s in store.list_sessions()? {
            println!("#{}  [{}]  {}({} 条消息)", s.id, s.created_at, s.title, s.message_count);
        }
        return Ok(());
    }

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

    // 会话:恢复旧会话则先载入历史;新会话延迟到首条输入时建(用首句当标题)
    let mut session_id = args.session;
    if let Some(sid) = session_id {
        let msgs = store.load_messages(sid)?;
        anyhow::ensure!(!msgs.is_empty(), "会话 #{sid} 不存在或为空");
        println!("(已恢复会话 #{sid},{} 条消息)", msgs.len());
        agent.load_history(msgs);
        if !args.no_save {
            agent = agent.with_sink(Arc::new(SqliteSink::new(store.clone(), sid)));
        }
    }

    println!("fons · 输入内容开始对话,exit 退出;回答期间 Ctrl+C 中断当前轮");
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

        // 新会话在首条输入时落库,标题取首句前 40 字符
        if session_id.is_none() && !args.no_save {
            let title: String = input.chars().take(40).collect();
            let sid = store.create_session(&title)?;
            session_id = Some(sid);
            agent = agent.with_sink(Arc::new(SqliteSink::new(store.clone(), sid)));
        }

        let mut streamed = false;
        let mut on_event = |ev: AgentEvent| match ev {
            AgentEvent::TextDelta(t) => {
                streamed = true;
                print!("{t}");
                let _ = std::io::stdout().flush();
            }
            AgentEvent::ToolStarted { name, .. } => println!("\n[工具] {name} …"),
            AgentEvent::ToolFinished { name, is_error, .. } => {
                println!("[工具] {name} {}", if is_error { "失败" } else { "完成" })
            }
            AgentEvent::TurnCompleted { usage } => println!(
                "\n—— 本轮完成(in {} / out {} tokens)",
                usage.input_tokens, usage.output_tokens
            ),
            AgentEvent::Error(e) => eprintln!("\n[错误] {e}"),
        };

        // Ctrl+C 只取消当前轮:监听任务在轮结束后撤销
        let cancel = CancellationToken::new();
        let watcher = {
            let cancel = cancel.clone();
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancel.cancel();
                }
            })
        };
        let result = agent.run_turn(input, &cancel, &mut on_event).await;
        watcher.abort();
        let _ = streamed;
        match result {
            Ok(_) => {}
            Err(EngineError::Cancelled) => println!("\n(已中断,可继续提问)"),
            Err(e) => eprintln!("\n[错误] {e}"),
        }
    }
    if let Some(sid) = session_id {
        println!("(会话已保存为 #{sid},下次 --session {sid} 可继续)");
    }
    Ok(())
}
