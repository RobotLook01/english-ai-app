import re
import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
import json
from google.genai import types

# ==========================================
# AI個人情報判定関数
# ==========================================
def check_pii_with_ai(input_text):
    """Gemini AIを使い、入力テキストに個人情報（PII）が含まれているかをJSON形式で厳密に判定する"""
    prompt = f"""
    あなたは厳格な個人情報保護（PII検知）の専門審査AIです。
    以下の【入力テキスト】を検査し、個人情報やプライバシーに関わる情報が含まれているか判定してください。

    【個人情報（PII）とみなす基準（1つでも該当すれば has_pii = true）】
    1. 個人名・人名（日本の苗字のみ、下の名前のみ、フルネーム、英語のファーストネーム・ラストネーム、ニックネーム、実在・架空の人物名すべて）
    2. 電話番号、メールアドレス、SNSアカウントID、マイナンバー、クレジットカード番号などの識別番号
    3. 具体的な住所（都道府県・市区町村と番地・建物名・部屋番号の組み合わせ、郵便番号など個人の居住地や特定の建物を特定できる表記。※「駅で道を聞く」「空港で案内する」などの一般的な公共施設名のみは false とする）
    4. 生年月日、年齢と所属の組み合わせなど、特定の個人を識別できる情報

    【出力ルール】
    必ず以下のJSON形式のみで出力してください。
    {{
        "has_pii": true または false,
        "detected_type": "検知した種類（例：人名、電話番号、住所、なし）",
        "reason": "ユーザーに表示する丁寧なブロック理由（has_piiがfalseの場合は空文字）"
    }}

    【入力テキスト】
    {input_text}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.0,  # 判定のブレをなくすため温度を0に設定
        ),
    )

    # AIが返したJSON文字列をPythonの辞書に変換
    result = json.loads(response.text)
    return result


# ==========================================
# 1. 初期設定（.env から APIキーと DB接続URL を読み込む）
# ==========================================
load_dotenv(override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    st.error(".env ファイルまたは環境変数に GEMINI_API_KEY が設定されていません。")
    st.stop()

client = genai.Client(api_key=GEMINI_API_KEY)

DATABASE_URL = os.getenv("DATABASE_URL", "")
if not DATABASE_URL:
    st.error(".env ファイルまたは環境変数に DATABASE_URL が設定されていません。")
    st.stop()

import psycopg2
from psycopg2.extras import RealDictCursor


# Python側の事前チェック関数
def validate_topic_input(topic_text):
    """入力されたテーマが安全かチェックする（問題があればエラーメッセージを返す）"""
    clean_text = topic_text.strip()

    # 1. 空欄・文字数チェック（異常に長い入力やプロンプト攻撃を防止）
    if not clean_text:
        return "テーマを入力してください。"
    if len(clean_text) > 100:
        return "テーマは100文字以内で入力してください。"

    # 2. 基本的なNGワードチェック（必要に応じてリストに追加可能）
    ng_words = ["死ね", "殺す", "バカ", "アホ", "暴力", "違法", "麻薬", "自殺"]
    for word in ng_words:
        if word in clean_text:
            return "不適切な表現が含まれているため、このテーマでは作成できません。"

    # 3. システム指示の上書き（プロンプトインジェクション）対策の簡易チェック
    if re.search(
        r"(ignore previous|システムプロンプト|命令を無視)",
        clean_text,
        re.IGNORECASE,
    ):
        return "システム上許可されていない文字列が含まれています。"

    return None  # 問題なし


# ==========================================
# 2. データベース操作関数（INSERT / SELECT / UPDATE / DELETE）
# ==========================================
def get_db_connection():
    """PostgreSQLへの接続を確立する（Host=形式・postgresql://形式の両方に対応）"""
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


def save_lesson(
    level, scene, topic, english_script, japanese_notes, speech_rate, audio_bytes
):
    """【INSERT】新規作成した教材と音声バイナリを親テーブル（english_lessons）に保存する"""
    sql = """
        INSERT INTO english_lessons
            (level, scene, topic, english_script, japanese_notes, speech_rate, audio_data)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        RETURNING id;
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                sql,
                (
                    level,
                    scene,
                    topic,
                    english_script,
                    japanese_notes,
                    speech_rate,
                    psycopg2.Binary(audio_bytes),
                ),
            )
            new_id = cur.fetchone()[0]
        conn.commit()
    return new_id


def search_lessons(level_filter, scene_filter, keyword, only_unmastered):
    """【SELECT】一覧用View（v_lesson_summaries）を WHERE 1=1 の動的SQLで絞り込み検索する"""
    sql = """
        SELECT id, level, scene, topic, is_mastered, phrase_count, created_at
        FROM v_lesson_summaries
        WHERE 1=1
    """
    params = []

    if level_filter != "すべて":
        sql += " AND level = %s"
        params.append(level_filter)

    if scene_filter != "すべて":
        sql += " AND scene = %s"
        params.append(scene_filter)

    if keyword.strip():
        sql += " AND topic ILIKE %s"
        params.append(f"%{keyword.strip()}%")

    if only_unmastered:
        sql += " AND is_mastered = FALSE"

    sql += " ORDER BY created_at DESC;"

    with get_db_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, tuple(params))
            return cur.fetchall()


def fetch_lesson_detail(lesson_id):
    """【SELECT】選択された1件の教材詳細と音声バイナリ（BYTEA）を取得する"""
    sql = "SELECT * FROM english_lessons WHERE id = %s;"
    with get_db_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (lesson_id,))
            return cur.fetchone()


def toggle_mastered(lesson_id, current_status):
    """【UPDATE】教材の習得済みフラグ（TRUE / FALSE）を切り替える"""
    sql = "UPDATE english_lessons SET is_mastered = %s WHERE id = %s;"
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (not current_status, lesson_id))
        conn.commit()


def add_phrase(lesson_id, english_phrase, japanese_meaning):
    """【INSERT】子テーブル（saved_phrases）にお気に入り・聞き返しフレーズを追加する"""
    sql = """
        INSERT INTO saved_phrases (lesson_id, english_phrase, japanese_meaning)
        VALUES (%s, %s, %s);
    """
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (lesson_id, english_phrase, japanese_meaning))
        conn.commit()


def fetch_phrases_by_lesson(lesson_id):
    """【SELECT】指定した教材に紐づくフレーズ一覧を取得する"""
    sql = """
        SELECT id, english_phrase, japanese_meaning, created_at
        FROM saved_phrases
        WHERE lesson_id = %s
        ORDER BY created_at ASC;
    """
    with get_db_connection() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(sql, (lesson_id,))
            return cur.fetchall()


def delete_phrase(phrase_id):
    """【DELETE】子テーブル（saved_phrases）から不要になったフレーズを削除する"""
    sql = "DELETE FROM saved_phrases WHERE id = %s;"
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (phrase_id,))
        conn.commit()


import asyncio
import time
import edge_tts


# ==========================================
# 3. AI・音声処理関数
# ==========================================
def build_lesson_prompt(level, scene, topic):

   #=====================================================================
   # Gemini側のプロンプト指示によるブロック（第2段階）
   # 【重要セキュリティルール】
   # もし指定された「テーマ」が、暴力・差別・性的表現・犯罪・誹謗中傷など、
   # 教育用の英会話教材として不適切な内容である場合は、教材を一切作成せず、
   # 「[BLOCKED]」という文字だけを出力してください。
   #=====================================================================

    """選択された難易度・場面・テーマから、AIへの指示文（プロンプト）を組み立てる"""
    return f"""
    あなたは優秀な英語講師です。以下の条件に合わせて、
    「まず長文で文脈とパターンを理解し、その後に会話と聞き返し表現を学ぶ」ための教材を作成してください。

    【条件】
    ・難易度：{level}
    ・場面：{scene}
    ・テーマ：{topic}

    以下の2つのブロック（[ENGLISH] と [NOTES]）に厳密に分けて出力してください。

    [ENGLISH]
    （ここにはAさんとBさんの英会話スクリプト（4往復・計8行）のみを書いてください。
    音声読み上げに使用するため、「A:」「B:」などの話者名や日本語訳、記号は一切含めず、
    1行ごとにセリフだけを改行して並べてください。）

    [NOTES]
    ### 1. 会話の前提となる長文（背景・パターン理解）
    （この会話が起きる背景や状況を説明する3〜4文の英語長文と、その自然な日本語訳）

    ### 2. 会話スクリプトの日本語訳
    （[ENGLISH]の8行に対応する日本語訳）

    ### 3. 聞き取れなかった時の「聞き返し・確認フレーズ」3選
    （この場面で相手の言葉が聞き取れなかったり意味を確認したりする時に使える実践的な質問フレーズ3つと和訳）

    ### 4. 発音・音の繋がり（リエゾン）のポイント
    （今回の英文の中で、単語同士が繋がって音が変わる箇所や、綴りと実際の音のギャップに注意すべき単語を3つ選び、カタカナ発音の目安とコツを解説）
    """


def generate_lesson_with_retry(prompt):
    """Gemini APIを呼び出し、混雑（503/429）時は自動リトライ＆別モデルへ切り替える"""
    models_to_try = ["gemini-3.5-flash-lite", "gemini-2.5-flash-lite"]

    for model_name in models_to_try:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name, contents=prompt
                )
                return response.text
            except Exception as e:
                error_msg = str(e)
                if (
                    "503" in error_msg
                    or "UNAVAILABLE" in error_msg
                    or "429" in error_msg
                ):
                    time.sleep(3)
                    continue
                raise e

    raise RuntimeError(
        "現在AIサーバーが大変混雑しています。少し時間を置いてから再度お試しください。"
    )


def parse_ai_response(result_text):
    """AIの回答を [ENGLISH]（音声用）と [NOTES]（長文・解説用）に分割する"""
    if "[ENGLISH]" in result_text and "[NOTES]" in result_text:
        parts = result_text.split("[NOTES]")
        english_part = parts[0].replace("[ENGLISH]", "").strip()
        notes_part = parts[1].strip()
    else:
        english_part = result_text.strip()
        notes_part = ""
    return english_part, notes_part


async def generate_dialogue_audio_bytes(lines, rate):
    """Aさん（女性ボイス）とBさん（男性ボイス）を1行ずつ音声生成し、メモリ上で結合する"""
    combined_audio = bytearray()
    for i, line in enumerate(lines):
        clean_line = line.strip()
        if not clean_line:
            continue
        # 偶数行は女性（Jenny）、奇数行は男性（Guy）の声で交互に読み上げる
        voice = "en-US-JennyNeural" if i % 2 == 0 else "en-US-GuyNeural"
        communicate = edge_tts.Communicate(clean_line, voice, rate=rate)
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                combined_audio.extend(chunk["data"])
    return bytes(combined_audio)


# ==========================================
# 4. 画面レイアウト（Streamlit）
# ==========================================
st.set_page_config(page_title="AI英会話教材＆データベース", layout="wide")
st.title("AI英会話教材ジェネレーター（PostgreSQL連携・検索版）")

LEVEL_OPTIONS = [
    "英検準2級レベル（基礎・日常）",
    "英検2級レベル（標準・実務）",
    "英検準1級レベル（応用・専門）",
]
SCENE_OPTIONS = [
    "日常会話",
    "観光案内・受付対応",
    "ビジネス・IT実務",
    "ニュース・社会トピック",
]

tab1, tab2 = st.tabs(
    ["1. 新規教材を作成・保存", "2. 教材の絞り込み検索＆フレーズ帳"]
)

# ==========================================
# タブ1：新規作成＆DB保存
# ==========================================
with tab1:
    col_level, col_scene = st.columns(2)
    with col_level:
        level = st.selectbox("難易度を選択", LEVEL_OPTIONS, index=1)
    with col_scene:
        scene = st.selectbox("場面・シチュエーションを選択", SCENE_OPTIONS, index=1)

    topic = st.text_input(
        "具体的なテーマを入力してください",
        "駅で外国人観光客に電車の乗り換えを案内する",
    )
    st.caption(
        "※個人情報（氏名・住所・電話番号など）や不適切な表現は入力しないでください。"
    )

    speed = st.slider("読み上げ速度（%）", -30, 20, -10, step=5)
    rate_str = f"{speed:+d}%"


    if st.button("AIで教材を作成してDBに保存する", type="primary"):
        try:
            # 第1段階：Pythonによる高速事前チェック（空欄・文字数・明確な電話番号/住所パターン）
            error_msg = validate_topic_input(topic)
            if error_msg:
                st.warning(error_msg)
                st.stop()

            # 第2段階：Gemini AIによる文脈ベースの個人情報（PII）判定
            with st.spinner("AIが個人情報の有無を安全チェック中です..."):
                pii_result = check_pii_with_ai(topic)

            if pii_result.get("has_pii"):
                detected = pii_result.get("detected_type", "個人情報")
                reason = pii_result.get(
                    "reason", "個人情報が含まれているため作成できません。"
                )
                st.error(f"【個人情報検知：{detected}】 {reason}")
                st.stop()

            # 第1・第2段階を両方クリアした場合のみ、教材作成とDB保存を実行
            with st.spinner(
                f"【{level} / {scene}】の教材と男女掛け合い音声を作成中です..."
            ):
                prompt = build_lesson_prompt(level, scene, topic)
                result_text = generate_lesson_with_retry(prompt)
                # 以下、音声生成とDB保存処理へ続く...

                # 正常時の音声生成・DB保存処理
                english_part, notes_part = parse_ai_response(
                    result_text
                )
                lines = english_part.splitlines()
                audio_bytes = asyncio.run(
                    generate_dialogue_audio_bytes(lines, rate_str)
                )
                saved_id = save_lesson(
                    level,
                    scene,
                    topic,
                    english_part,
                    notes_part,
                    rate_str,
                    audio_bytes,
                )
                st.success(
                    f"データベースに保存しました！（教材ID: {saved_id}）"
                )

                st.subheader("英会話スクリプト（音声再生）")
                st.write(english_part)
                st.audio(audio_bytes, format="audio/mp3")

                if notes_part:
                    st.subheader(
                        "長文読解・和訳・聞き返し＆発音ポイント"
                    )
                    st.write(notes_part)
        except Exception as e:
            st.error(f"エラーが発生しました: {e}")

    # ==============================================================================================================================
    #if st.button("AIで教材を作成してDBに保存する", type="primary"):
    #    try:
    #        # 第1段階：Python・Presidioによる事前チェック（空欄・文字数・電話番号・住所・NGワード・個人名）
    #        error_msg = validate_topic_input(topic)
    #
    #        if error_msg:
    #            st.warning(error_msg)
    #        else:
    #            # 事前チェックを通過した場合のみ、AI生成と音声合成を実行
    #            with st.spinner(
    #                f"【{level} / {scene}】の教材と男女掛け合い音声を作成中です..."
    #            ):
    #                prompt = build_lesson_prompt(level, scene, topic)
    #                result_text = generate_lesson_with_retry(prompt)
    #
    #               # 第2段階：AIが不適切・個人情報ありと判断して [BLOCKED] を返した場合
    #                if "[BLOCKED]" in result_text:
    #                    st.warning(
    #                        "個人情報または教育教材として適切でないテーマと判断されたため、生成をブロックしました。別のテーマをお試しください。"
    #                    )
    #                else:
    #                    # 正常時の音声生成・DB保存処理
    #                    english_part, notes_part = parse_ai_response(
    #                        result_text
    #                    )
    #                    lines = english_part.splitlines()
    #                    audio_bytes = asyncio.run(
    #                        generate_dialogue_audio_bytes(lines, rate_str)
    #                    )
    #                    saved_id = save_lesson(
    #                        level,
    #                        scene,
    #                        topic,
    #                        english_part,
    #                        notes_part,
    #                        rate_str,
    #                        audio_bytes,
    #                    )
    #                    st.success(
    #                        f"データベースに保存しました！（教材ID: {saved_id}）"
    #                    )
    #
    #                    st.subheader("英会話スクリプト（音声再生）")
    #                    st.write(english_part)
    #                    st.audio(audio_bytes, format="audio/mp3")#
    #
    #                    if notes_part:
    #                        st.subheader(
    #                            "長文読解・和訳・聞き返し＆発音ポイント"
    #                        )
    #                        st.write(notes_part)
    #
    #    except Exception as e:
    #        st.error(f"エラーが発生しました: {e}")
    # ============================================================================================================================== 

 # ==========================================
# タブ2：動的SQL絞り込み検索＆お気に入りフレーズ帳
# ==========================================
with tab2:
    st.subheader("保存済み教材の絞り込み検索（View：v_lesson_summaries）")

    # 検索条件エリア（3列＋チェックボックス）
    s_col1, s_col2, s_col3 = st.columns([2, 2, 3])
    with s_col1:
        level_filter = st.selectbox(
            "難易度で絞り込み", ["すべて"] + LEVEL_OPTIONS
        )
    with s_col2:
        scene_filter = st.selectbox("場面で絞り込み", ["すべて"] + SCENE_OPTIONS)
    with s_col3:
        keyword = st.text_input(
            "テーマのキーワード検索（部分一致）", placeholder="例：駅、案内、打ち合わせ"
        )

    only_unmastered = st.checkbox("「未習得」の教材のみ表示する")

    try:
        # 動的SQL（WHERE 1=1）による検索実行
        lessons = search_lessons(
            level_filter, scene_filter, keyword, only_unmastered
        )

        if not lessons:
            st.info(
                "条件に一致する教材が見つかりませんでした。検索条件を変えるか、新規作成してください。"
            )
        else:
            st.caption(f"検索結果：{len(lessons)} 件")

            options = {
                f"[{'習得済' if r['is_mastered'] else '未習得'}] ID:{r['id']} | {r['level'].split('（')[0]} | {r['scene']} | {r['topic']} (登録フレーズ:{r['phrase_count']}件)": r[
                    "id"
                ]
                for r in lessons
            }
            selected_label = st.selectbox(
                "復習・フレーズ登録する教材を選択", list(options.keys())
            )
            selected_id = options[selected_label]

            # 選択された1件の詳細・音声バイナリを取得
            detail = fetch_lesson_detail(selected_id)

            if detail:
                st.divider()
                # 左側：教材内容と音声再生 ／ 右側：子テーブル（フレーズ帳）管理
                left_col, right_col = st.columns([3, 2])

                with left_col:
                    h_col1, h_col2 = st.columns([3, 1])
                    with h_col1:
                        st.markdown(f"### {detail['topic']}")
                        st.caption(
                            f"難易度: {detail['level']} ／ 場面: {detail['scene']} ／ 速度: {detail['speech_rate']}"
                        )
                    with h_col2:
                        btn_label = (
                            "未習得に戻す"
                            if detail["is_mastered"]
                            else "習得済みにする"
                        )
                        if st.button(btn_label, key=f"toggle_{detail['id']}"):
                            toggle_mastered(detail["id"], detail["is_mastered"])
                            st.rerun()

                    if detail["audio_data"]:
                        st.audio(bytes(detail["audio_data"]), format="audio/mp3")

                    st.markdown("#### 英会話スクリプト")
                    st.write(detail["english_script"])

                    if detail["japanese_notes"]:
                        with st.expander(
                            "長文読解・和訳・聞き返し＆発音ポイントを表示",
                            expanded=True,
                        ):
                            st.write(detail["japanese_notes"])

                with right_col:
                    st.markdown("### 重要・聞き返しフレーズ帳")
                    st.caption(
                        "この教材から覚えたい表現や聞き返しフレーズを子テーブル（saved_phrases）に保存できます。"
                    )

                    # フレーズ新規登録フォーム
                    with st.form(
                        key=f"phrase_form_{detail['id']}", clear_on_submit=True
                      ):
                      new_en = st.text_input(
                        "英語フレーズ",
                        placeholder="例：Could you say that again more slowly?",
                      )
                      new_ja = st.text_input(
                        "日本語訳・メモ",
                        placeholder="例：もう少しゆっくりもう一度言っていただけますか？",
                      )
                      submitted = st.form_submit_button("フレーズ帳に追加")
                      if submitted:
                        if new_en.strip():
                          add_phrase(
                            detail["id"], new_en.strip(), new_ja.strip()
                          )
                          st.success("フレーズを追加しました！")
                          st.rerun()
                        else:
                          st.warning("英語フレーズを入力してください。")

                    # 登録済みフレーズの一覧表示と削除ボタン
                    phrases = fetch_phrases_by_lesson(detail["id"])
                    if not phrases:
                        st.info("まだ登録されたフレーズはありません。")
                    else:
                        for p in phrases:
                            with st.container(border=True):
                                p_col1, p_col2 = st.columns([4, 1])
                                with p_col1:
                                    st.markdown(f"**{p['english_phrase']}**")
                                    if p["japanese_meaning"]:
                                        st.caption(p["japanese_meaning"])
                                with p_col2:
                                    if st.button(
                                        "削除", key=f"del_phrase_{p['id']}"
                                    ):
                                        delete_phrase(p["id"])
                                        st.rerun()

    except Exception as e:
        st.error(f"検索・データ取得エラー: {e}")