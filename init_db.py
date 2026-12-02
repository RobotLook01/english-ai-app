import os
import psycopg2
from dotenv import load_dotenv

# .envファイルからDATABASE_URLを読み込む
load_dotenv()
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError(
        ".envファイルに DATABASE_URL が設定されていません。確認してください。"
    )

# テーブルとインデックスを作成するSQL
create_table_sql = """
CREATE TABLE IF NOT EXISTS english_lessons (
    id SERIAL PRIMARY KEY,
    topic VARCHAR(200) NOT NULL,
    english_script TEXT NOT NULL,
    japanese_notes TEXT,
    speech_rate VARCHAR(10) DEFAULT '-10%',
    audio_data BYTEA,
    is_mastered BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_english_lessons_created_at
ON english_lessons (created_at DESC);
"""

print("RenderのPostgreSQLに接続しています...")
with psycopg2.connect(DATABASE_URL) as conn:
    with conn.cursor() as cur:
        cur.execute(create_table_sql)
    conn.commit()

print("テーブル（english_lessons）の作成が完了しました！")
