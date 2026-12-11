from pathlib import Path
from datetime import datetime
import sqlite3
import json
import uuid
from contextlib import contextmanager


class Storage:
    def __init__(self, output_dir):
        self.root = Path(output_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "history.sqlite3"
        with self.connection() as con:
            con.execute(
                "CREATE TABLE IF NOT EXISTS analyses(id TEXT PRIMARY KEY, sample_id TEXT, created TEXT, json_path TEXT)"
            )
            con.execute(
                "CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY, session_id TEXT, created TEXT, question TEXT, answer TEXT, trace TEXT, status TEXT)"
            )

    @contextmanager
    def connection(self):
        con = sqlite3.connect(self.db)
        try:
            with con:
                yield con
        finally:
            con.close()

    def new_folder(self, sample_id):
        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
        rid = f"{stamp}_{sample_id}_{uuid.uuid4().hex[:8]}"
        folder = self.root / rid
        folder.mkdir()
        return rid, folder

    def save_analysis(self, result, folder):
        path = Path(folder) / "result.json"
        path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        with self.connection() as con:
            con.execute(
                "INSERT INTO analyses VALUES(?,?,?,?)",
                (result["record_id"], result["sample_id"], result["created_at"], str(path)),
            )

    def get(self, record_id):
        with self.connection() as con:
            row = con.execute("SELECT json_path FROM analyses WHERE id=?", (record_id,)).fetchone()
        if not row:
            raise ValueError("Analysis record not found.")
        return json.loads(Path(row[0]).read_text(encoding="utf-8"))

    def recent(self, limit=10):
        with self.connection() as con:
            rows = con.execute(
                "SELECT id,sample_id,created FROM analyses ORDER BY created DESC LIMIT ?",
                (max(1, min(int(limit), 30)),),
            ).fetchall()
        return [{"record_id": r[0], "sample_id": r[1], "created_at": r[2]} for r in rows]

    def chat(self, session_id, question, answer, trace, status="ok"):
        with self.connection() as con:
            con.execute(
                "INSERT INTO conversations VALUES(?,?,?,?,?,?,?)",
                (
                    uuid.uuid4().hex,
                    session_id,
                    datetime.now().astimezone().isoformat(),
                    question,
                    answer,
                    json.dumps(trace, ensure_ascii=False),
                    status,
                ),
            )

    def sessions(self, limit=20):
        with self.connection() as con:
            rows = con.execute(
                "SELECT session_id,MAX(created) FROM conversations GROUP BY session_id ORDER BY MAX(created) DESC LIMIT ?",
                (max(1, min(int(limit), 50)),),
            ).fetchall()
            results = []
            for session_id, created in rows:
                question = con.execute(
                    "SELECT question FROM conversations WHERE session_id=? ORDER BY created,rowid LIMIT 1",
                    (session_id,),
                ).fetchone()[0]
                results.append(
                    {
                        "session_id": session_id,
                        "title": question.strip().replace("\n", " ")[:32],
                        "updated_at": created,
                    }
                )
        return results

    def conversation(self, session_id):
        with self.connection() as con:
            rows = con.execute(
                "SELECT question,answer,trace,status FROM conversations WHERE session_id=? ORDER BY created,rowid",
                (session_id,),
            ).fetchall()
        return [
            {"question": q, "answer": a, "trace": json.loads(t), "status": s} for q, a, t, s in rows
        ]
