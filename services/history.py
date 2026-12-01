import sqlite3
from pathlib import Path
from datetime import datetime
def db(path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(path); c.row_factory=sqlite3.Row; return c
def init_db(path):
    with db(path) as c: c.execute("""CREATE TABLE IF NOT EXISTS classifications(id INTEGER PRIMARY KEY,category TEXT,confidence REAL,points INTEGER,impact REAL,created_at TEXT)""")
def add_record(path,cat,conf,pts,impact):
    with db(path) as c: c.execute("INSERT INTO classifications(category,confidence,points,impact,created_at) VALUES(?,?,?,?,?)",(cat,conf,pts,impact,datetime.now().isoformat(timespec="seconds")))
def get_history(path,limit=50):
    with db(path) as c: return [dict(r) for r in c.execute("SELECT * FROM classifications ORDER BY id DESC LIMIT ?",(limit,))]
def get_stats(path):
    with db(path) as c:
        total=c.execute("SELECT COUNT(*) FROM classifications").fetchone()[0]
        points=c.execute("SELECT COALESCE(SUM(points),0) FROM classifications").fetchone()[0]
        impact=c.execute("SELECT COALESCE(SUM(impact),0) FROM classifications").fetchone()[0]
        rows=c.execute("SELECT category,COUNT(*) n FROM classifications GROUP BY category").fetchall()
    return {"total":total,"points":points,"impact":round(impact,4),"distribution":{r["category"]:r["n"] for r in rows}}
