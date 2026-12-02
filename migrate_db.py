import os
import psycopg2
from dotenv import load_dotenv

load_dotenv(override=True)
DATABASE_URL = os.getenv("DATABASE_URL", "")


def get_db_connection():
    if DATABASE_URL.startswith("Host="):
        parts = dict(
            item.split("=", 1) for item in DATABASE_URL.split(";") if "=" in item
        )
        host = parts.get("Host", "")
        if host and "." not in host:
            host = f"{host}.singapore-postgres.render.com"
        return psycopg2.connect(
            host=host,
            port=parts.get("Port", "5432"),
            dbname=parts.get("Database", ""),
            user=parts.get("Username", ""),
            password=parts.get("Password", ""),
            sslmode="require",
        )
    return psycopg2.connect(DATABASE_URL)


migration_sql = """
-- 1. 親テーブル（english_lessons）に専用カラムを追加
ALTER TABLE english_lessons
    ADD COLUMN IF NOT EXISTS level VARCHAR(50) DEFAULT '英検2級レベル',
    ADD COLUMN IF NOT EXISTS scene VARCHAR(50) DEFAULT '観光案内・受付対応';

-- 絞り込み検索用の複合インデックス
CREATE INDEX IF NOT EXISTS idx_lessons_level_scene
ON english_lessons (level, scene);

-- 2. 子テーブル（お気に入り・聞き返しフレーズ帳）の作成
CREATE TABLE IF NOT EXISTS saved_phrases (
    id SERIAL PRIMARY KEY,
    lesson_id INTEGER NOT NULL REFERENCES english_lessons(id) ON DELETE CASCADE,
    english_phrase TEXT NOT NULL,
    japanese_meaning TEXT,
    is_favorite BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_saved_phrases_lesson_id
ON saved_phrases (lesson_id);

-- 3. 一覧・絞り込み検索用のデータベースView（ファンアウト防止のため集計サブクエリを結合）
CREATE OR REPLACE VIEW v_lesson_summaries AS
SELECT
    l.id,
    l.level,
    l.scene,
    l.topic,
    l.speech_rate,
    l.is_mastered,
    l.created_at,
    COALESCE(p.phrase_count, 0) AS phrase_count
FROM english_lessons l
LEFT JOIN (
    SELECT lesson_id, COUNT(*) AS phrase_count
    FROM saved_phrases
    GROUP BY lesson_id
) p ON l.id = p.lesson_id;
"""

print("データベースの拡張（カラム追加・子テーブル・View作成）を実行します...")
with get_db_connection() as conn:
    with conn.cursor() as cur:
        cur.execute(migration_sql)
    conn.commit()

print("データベースの拡張が完了しました！")
