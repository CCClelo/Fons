//! fons-session:SQLite 会话持久化(rusqlite bundled + WAL)。
//!
//! 消息按 (session_id, seq) 有序存储,内容整体存 JSON——消息模型演进
//! 由 serde 兼容性兜底。FTS5 跨会话搜索是二期工作,建表时不预置虚表,
//! 届时用迁移补(rusqlite bundled 自带 FTS5 编译)。

use std::path::Path;
use std::sync::Mutex;

use fons_core::{HistorySink, Message};
use rusqlite::Connection;

#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("数据库错误: {0}")]
    Db(#[from] rusqlite::Error),
    #[error("序列化错误: {0}")]
    Serde(#[from] serde_json::Error),
}

pub struct SessionStore {
    conn: Mutex<Connection>,
}

/// 会话列表条目。
pub struct SessionInfo {
    pub id: i64,
    pub title: String,
    pub created_at: String,
    pub message_count: i64,
}

impl SessionStore {
    /// 打开(不存在则创建)数据库,启用 WAL。
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SessionError> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                let _ = std::fs::create_dir_all(parent);
            }
        }
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS sessions (
                 id         INTEGER PRIMARY KEY AUTOINCREMENT,
                 title      TEXT NOT NULL,
                 created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
             );
             CREATE TABLE IF NOT EXISTS messages (
                 id         INTEGER PRIMARY KEY AUTOINCREMENT,
                 session_id INTEGER NOT NULL REFERENCES sessions(id),
                 seq        INTEGER NOT NULL,
                 role       TEXT NOT NULL,
                 content    TEXT NOT NULL,
                 UNIQUE (session_id, seq)
             );",
        )?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    pub fn create_session(&self, title: &str) -> Result<i64, SessionError> {
        let conn = self.conn.lock().unwrap();
        conn.execute("INSERT INTO sessions (title) VALUES (?1)", [title])?;
        Ok(conn.last_insert_rowid())
    }

    pub fn append_message(&self, session_id: i64, msg: &Message) -> Result<(), SessionError> {
        let role = serde_json::to_string(&msg.role)?;
        let content = serde_json::to_string(&msg.content)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO messages (session_id, seq, role, content)
             SELECT ?1, COALESCE(MAX(seq), 0) + 1, ?2, ?3 FROM messages WHERE session_id = ?1",
            rusqlite::params![session_id, role.trim_matches('"'), content],
        )?;
        Ok(())
    }

    pub fn load_messages(&self, session_id: i64) -> Result<Vec<Message>, SessionError> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT role, content FROM messages WHERE session_id = ?1 ORDER BY seq",
        )?;
        let rows = stmt.query_map([session_id], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (role, content) = row?;
            out.push(Message {
                role: serde_json::from_str(&format!("\"{role}\""))?,
                content: serde_json::from_str(&content)?,
            });
        }
        Ok(out)
    }

    pub fn list_sessions(&self) -> Result<Vec<SessionInfo>, SessionError> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT s.id, s.title, s.created_at,
                    (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id)
             FROM sessions s ORDER BY s.id DESC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(SessionInfo {
                id: row.get(0)?,
                title: row.get(1)?,
                created_at: row.get(2)?,
                message_count: row.get(3)?,
            })
        })?;
        Ok(rows.collect::<Result<Vec<_>, _>>()?)
    }
}

/// 把某个会话绑定成 engine 的 HistorySink:每条消息追加即落盘。
/// 持久化失败只记日志,不打断对话(见 HistorySink 契约)。
pub struct SqliteSink {
    store: std::sync::Arc<SessionStore>,
    session_id: i64,
}

impl SqliteSink {
    pub fn new(store: std::sync::Arc<SessionStore>, session_id: i64) -> Self {
        Self { store, session_id }
    }
}

impl HistorySink for SqliteSink {
    fn append(&self, message: &Message) {
        if let Err(e) = self.store.append_message(self.session_id, message) {
            tracing::warn!("会话持久化失败(继续对话): {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fons_core::{ContentBlock, Role};

    #[test]
    fn roundtrip() {
        let store = SessionStore::open(":memory:").unwrap();
        let sid = store.create_session("测试会话").unwrap();
        store.append_message(sid, &Message::user_text("你好")).unwrap();
        store
            .append_message(
                sid,
                &Message {
                    role: Role::Assistant,
                    content: vec![
                        ContentBlock::Text {
                            text: "在".to_string(),
                        },
                        ContentBlock::ToolUse {
                            id: "t1".to_string(),
                            name: "grep".to_string(),
                            input: serde_json::json!({"pattern": "x"}),
                        },
                    ],
                },
            )
            .unwrap();
        let msgs = store.load_messages(sid).unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].plain_text(), "你好");
        assert_eq!(msgs[1].tool_uses().len(), 1);
        let list = store.list_sessions().unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].message_count, 2);
    }
}
