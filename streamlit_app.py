import streamlit as st
from dotenv import load_dotenv

from app.generation.answer_service import generate_answer_with_relevance
from app.generation.comparator import compare_documents
from app.generation.generate_answer import generate_answer
from app.generation.report_builder import (
    REPORT_TEMPLATES,
    build_management_report,
    decompose_business_issue,
)
from app.retrieval.search_chunks import (
    list_document_ids,
    search_chunks,
    search_chunks_hybrid,
)


load_dotenv()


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
if "pending_retrieval_mode" not in st.session_state:
    st.session_state.pending_retrieval_mode = None
if "management_report" not in st.session_state:
    st.session_state.management_report = None
if "management_report_queries" not in st.session_state:
    st.session_state.management_report_queries = []
if "management_report_error" not in st.session_state:
    st.session_state.management_report_error = None


available_document_ids = list_document_ids()
mode = st.sidebar.radio(
    "モード",
    ["通常質問", "資料比較", "経営課題レポート生成"],
    key="mode",
)
retrieval_mode = st.sidebar.radio(
    "検索方式",
    ["hybrid", "vector"],
    format_func=lambda value: (
        "ハイブリッド（ベクトル + BM25 + RRF）"
        if value == "hybrid"
        else "ベクトル（従来方式）"
    ),
    help="ベクトル方式では既存の類似度しきい値判定を使用します。",
    key="retrieval_mode",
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


def display_management_report(report):
    st.subheader("論点ごとの根拠状況")
    for section in report["sections"]:
        status = section["status"]
        status_label = {
            "found": "✅ found",
            "not_found": "⚠️ not_found",
            "timeout": "⏱️ timeout",
            "error": "❌ error",
        }.get(status, f"❌ {status}")
        with st.expander(f"{status_label} — {section['sub_query']}"):
            if status == "found":
                comparison = section.get("comparison") or {}
                summary = comparison.get("summary_markdown")
                if summary:
                    st.markdown(summary)
                sources = section.get("sources", [])
                if sources:
                    st.caption(f"出典: {format_sources(sources)}")
            elif status == "not_found":
                st.warning(section.get("message", "資料に記載なし（要別途調査）"))
            else:
                st.error(section.get("message", "取得失敗"))

    st.subheader("レポートプレビュー")
    st.markdown(report["report_markdown"])
    st.download_button(
        "Markdownをダウンロード",
        data=report["report_markdown"].encode("utf-8"),
        file_name="management_report.md",
        mime="text/markdown; charset=utf-8",
        key="download_management_report",
    )


def display_message(message):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("retrieval_info"):
            st.caption(message["retrieval_info"])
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

if mode == "経営課題レポート生成":
    st.header("経営課題レポート生成")
    template_names = ["自由入力", *REPORT_TEMPLATES]
    template_name = st.selectbox(
        "調査テンプレート",
        options=template_names,
        key="report_template",
    )
    issue = st.text_area(
        "経営課題",
        placeholder="例：製造現場でのDX推進について、導入状況や課題を整理したい",
        help="テンプレートを選んだ場合は、課題の詳細を入力できます。空欄ならテンプレート名を課題として使います。",
        key="report_issue",
    )
    preview_clicked = st.button(
        "論点に分解してプレビュー",
        key="preview_report_queries",
    )
    generate_clicked = st.button(
        "レポートを生成",
        type="primary",
        key="generate_management_report",
    )

    if preview_clicked or generate_clicked:
        st.session_state.management_report = None
        st.session_state.management_report_queries = []
        st.session_state.management_report_error = None
        template_key = REPORT_TEMPLATES.get(template_name)
        report_issue = issue.strip() or (
            template_name if template_key is not None else issue
        )
        try:
            sub_queries = decompose_business_issue(issue, template_key=template_key)
            st.session_state.management_report_queries = sub_queries
            if generate_clicked:
                def report_search_fn(query, document_ids=None):
                    target_document_ids = (
                        document_ids or available_document_ids or None
                    )
                    limit = 5 * len(target_document_ids) if target_document_ids else 5
                    search_function = (
                        search_chunks_hybrid
                        if retrieval_mode == "hybrid"
                        else search_chunks
                    )
                    return search_function(
                        query,
                        limit=limit,
                        document_ids=target_document_ids,
                    )

                st.session_state.management_report = build_management_report(
                    report_issue,
                    sub_queries,
                    report_search_fn,
                    document_ids=selected_document_ids or None,
                )
        except Exception as error:
            st.session_state.management_report_error = str(error)

    if st.session_state.management_report_error:
        st.error(
            "レポートを処理できませんでした: "
            f"{st.session_state.management_report_error}"
        )

    if st.session_state.management_report_queries:
        st.subheader("調査論点")
        for index, sub_query in enumerate(
            st.session_state.management_report_queries,
            start=1,
        ):
            st.markdown(f"{index}. {sub_query}")

    if st.session_state.management_report is not None:
        display_management_report(st.session_state.management_report)

question = None
if mode != "経営課題レポート生成":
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
    st.session_state.pending_retrieval_mode = retrieval_mode
    st.session_state.processing = True
    st.rerun()

if st.session_state.pending_question is not None:
    pending_question = st.session_state.pending_question
    pending_mode = st.session_state.pending_mode or "通常質問"
    pending_document_ids = st.session_state.pending_document_ids
    pending_retrieval_mode = (
        st.session_state.pending_retrieval_mode or "hybrid"
    )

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
                    search_function = (
                        search_chunks_hybrid
                        if pending_retrieval_mode == "hybrid"
                        else search_chunks
                    )
                    chunks = search_function(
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
                    if not chunks and (
                        pending_mode == "資料比較"
                        or pending_retrieval_mode == "vector"
                    ):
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
                            label=(
                                "検索結果の根拠を確認しています…"
                                if pending_retrieval_mode == "hybrid"
                                else "回答を生成しています…"
                            ),
                            state="running",
                        )
                        try:
                            answer_function = (
                                generate_answer_with_relevance
                                if pending_retrieval_mode == "hybrid"
                                else generate_answer
                            )
                            result = answer_function(pending_question, chunks)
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
                            if pending_retrieval_mode == "hybrid":
                                relevance = result["relevance"]
                                if result["abstained"]:
                                    missing_terms = "、".join(
                                        relevance["missing_terms"]
                                    ) or "なし"
                                    assistant_message["retrieval_info"] = (
                                        "検索方式: hybrid · CRAG判定で棄権 "
                                        f"(欠落語: {missing_terms}、"
                                        f"カバー率: {relevance['coverage']:.2f})"
                                    )
                                    status.update(
                                        label="根拠が不十分なため回答を見送りました",
                                        state="complete",
                                    )
                                else:
                                    assistant_message["retrieval_info"] = (
                                        "検索方式: hybrid · CRAG判定で根拠あり "
                                        f"(カバー率: {relevance['coverage']:.2f})"
                                    )
                                    status.update(
                                        label="回答を作成しました",
                                        state="complete",
                                    )
                            else:
                                status.update(
                                    label="回答を作成しました",
                                    state="complete",
                                )

    st.session_state.messages.append(assistant_message)
    st.session_state.pending_question = None
    st.session_state.pending_mode = None
    st.session_state.pending_document_ids = []
    st.session_state.pending_retrieval_mode = None
    st.session_state.processing = False
    st.rerun()
