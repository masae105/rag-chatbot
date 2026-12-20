import streamlit as st

from app.generation.comparator import compare_documents
from app.generation.generate_answer import generate_answer
from app.retrieval.search_chunks import list_document_ids, search_chunks


st.set_page_config(page_title="RAGチャットボット", page_icon="💬")
st.title("RAGチャットボット")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "processing" not in st.session_state:
    st.session_state.processing = False
if "pending_mode" not in st.session_state:
    st.session_state.pending_mode = None
if "pending_document_ids" not in st.session_state:
    st.session_state.pending_document_ids = []


available_document_ids = list_document_ids()
mode = st.sidebar.radio(
    "モード",
    ["通常質問", "資料比較"],
    key="mode",
)
selected_document_ids = st.sidebar.multiselect(
    "対象資料",
    options=available_document_ids,
    help="未選択の場合は全資料を対象にします。",
    key="selected_document_ids",
)
if not available_document_ids:
    st.sidebar.caption("資料一覧を取得できないか、登録資料がありません。")


def format_sources(sources):
    labels = []
    for source in sources:
        details = [source.get("reference", "出典")]
        if source.get("page_number") is not None:
            details.append(f"ページ: {source['page_number']}")
        if source.get("chunk_number") is not None:
            details.append(f"チャンク: {source['chunk_number']}")
        labels.append(f"{source.get('document_id', '資料')}（{', '.join(details)}）")
    return "、".join(labels)


def display_comparison(comparison):
    common_tab, differences_tab, unique_tab = st.tabs(
        ["共通点", "相違点", "固有点"]
    )
    with common_tab:
        if comparison["common_points"]:
            for point in comparison["common_points"]:
                st.markdown(f"**{point['topic']}**: {point['point']}")
                st.caption(f"出典: {format_sources(point['sources'])}")
        else:
            st.info("共通点は確認できませんでした。")

    with differences_tab:
        if comparison["differences"]:
            for difference in comparison["differences"]:
                st.markdown(f"**{difference['topic']}**")
                for observation in difference["observations"]:
                    statement = observation.get("fact") or observation["quote"]
                    st.markdown(f"- {observation['document_id']}: {statement}")
                    st.caption(f"出典: {format_sources(observation['sources'])}")
        else:
            st.info("相違点は確認できませんでした。")

    with unique_tab:
        if comparison["unique_points"]:
            for point in comparison["unique_points"]:
                st.markdown(
                    f"**{point['document_id']} / {point['topic']}**: "
                    f"{point['point']}"
                )
                st.caption(f"出典: {format_sources(point['sources'])}")
        else:
            st.info("資料固有の記載は確認できませんでした。")


def display_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for source in message.get("sources", []):
            caption = (
                f"{source['reference']} · 文書ID: {source['document_id']} · "
                f"ページ: {source['page_number']}"
            )
            if source.get("chunk_number") is not None:
                caption += f" · チャンク: {source['chunk_number']}"
            st.caption(caption)
        if "comparison" in message:
            display_comparison(message["comparison"])


for chat_message in st.session_state.messages:
    display_message(chat_message)

question = st.chat_input(
    "質問を入力してください",
    disabled=st.session_state.processing,
)

if question and question.strip() and not st.session_state.processing:
    user_message = {"role": "user", "content": question}
    st.session_state.messages.append(user_message)
    st.session_state.pending_question = question
    st.session_state.pending_mode = mode
    st.session_state.pending_document_ids = selected_document_ids
    st.session_state.processing = True
    st.rerun()

if st.session_state.pending_question is not None:
    pending_question = st.session_state.pending_question
    pending_mode = st.session_state.pending_mode or "通常質問"
    pending_document_ids = st.session_state.pending_document_ids

    with st.chat_message("assistant"):
        with st.status("関連資料を検索しています…", expanded=True) as status:
            if pending_mode == "資料比較":
                comparison_document_ids = (
                    pending_document_ids or available_document_ids
                )
            else:
                comparison_document_ids = []
            if pending_mode == "資料比較" and len(comparison_document_ids) < 2:
                assistant_message = {
                    "role": "assistant",
                    "content": "資料比較には比較対象が2件以上必要です。サイドバーで資料を選択するか、登録済み資料を確認してください。",
                }
                status.update(label="比較対象が不足しています", state="complete")
            else:
                try:
                    chunks = search_chunks(
                        pending_question,
                        limit=(
                            5 * len(comparison_document_ids)
                            if pending_mode == "資料比較"
                            else 5
                        ),
                        document_ids=(
                            comparison_document_ids
                            if pending_mode == "資料比較"
                            else pending_document_ids or None
                        ),
                    )
                except Exception as error:
                    assistant_message = {
                        "role": "assistant",
                        "content": f"検索中にエラーが発生しました: {error}",
                    }
                    status.update(label="検索に失敗しました", state="error")
                else:
                    if not chunks:
                        assistant_message = {
                            "role": "assistant",
                            "content": "関連する資料が見つかりませんでした。",
                        }
                        status.update(label="検索が完了しました", state="complete")
                    elif pending_mode == "資料比較":
                        status.update(
                            label="資料を比較しています…",
                            state="running",
                        )
                        try:
                            result = compare_documents(
                                pending_question,
                                chunks,
                                document_ids=comparison_document_ids,
                            )
                        except Exception as error:
                            assistant_message = {
                                "role": "assistant",
                                "content": f"資料の比較中にエラーが発生しました: {error}",
                            }
                            status.update(label="資料比較に失敗しました", state="error")
                        else:
                            assistant_message = {
                                "role": "assistant",
                                "content": result["summary_markdown"],
                                "comparison": result,
                            }
                            status.update(label="資料比較が完了しました", state="complete")
                    else:
                        status.update(
                            label="回答を生成しています…",
                            state="running",
                        )
                        try:
                            result = generate_answer(pending_question, chunks)
                        except Exception as error:
                            assistant_message = {
                                "role": "assistant",
                                "content": f"回答の作成中にエラーが発生しました: {error}",
                            }
                            status.update(label="回答の生成に失敗しました", state="error")
                        else:
                            assistant_message = {
                                "role": "assistant",
                                "content": result["answer"],
                                "sources": result["sources"],
                            }
                            status.update(label="回答を作成しました", state="complete")

    st.session_state.messages.append(assistant_message)
    st.session_state.pending_question = None
    st.session_state.pending_mode = None
    st.session_state.pending_document_ids = []
    st.session_state.processing = False
    st.rerun()
