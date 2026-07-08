//! fons-session:会话持久化(M3 实现)。
//!
//! 规划:rusqlite(bundled)+ WAL;messages 表 + FTS5 虚表为二期
//! 跨会话搜索预留(对标 Python 版 hermes_state.SessionDB)。
//! M1/M2 阶段引擎持内存历史,本 crate 先占位以固定 workspace 结构。
