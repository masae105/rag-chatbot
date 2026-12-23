# RAG型チャットボット（中小製造業向け公開資料検索・根拠検証システム）

公開されているPDF資料を検索し、資料の記述を根拠として回答するRAG型チャットボットです。  
設計思想・アーキテクチャ選定理由・検証結果の詳細については、同封のレポート **`RAGによる文書検索・回答生成システムの設計と検証_最終提出版.pdf`**（全13ページ）をご参照ください。

---

## 1. 課題に対する前提・仮定とプロジェクト概要

本課題の自由度の高い要件に対し、実務での活用イメージと技術選定の妥当性を明確にするため、以下の前提・仮定を置いて設計・実装を行いました。

### 想定した業務シーンと仮定の理由
- **想定利用者・業務：** 中小製造業（従業員約100人規模）の経営者・経営幹部が、IPA（情報処理推進機構）などの公的機関が公開する調査白書（`DOC-001_ipa_dxwp2023-sme.pdf` 等）から、DX推進や業界動向に関する経営判断の根拠を検索・整理するシーンを想定しました。
- **対象資料の仮定理由：** 経営判断に用いる調査資料では、単なる要約ではなく「従業員規模（例：100人以下）」「割合（%）」「比較条件（〜より高い・低い）」といった**数値・条件の正確性と出典ページの明示**が不可欠となるため、RAGの精度検証テーマとして採用しました。
- **完全ローカル構成（Ollama + PostgreSQL）を採用した理由：** オープンソース・無料ツールの推奨要件を満たしつつ、将来的に企業の社内文書・経営課題を入力する運用を見据え、**外部APIへデータを送信しないオンプレミス完結型の構成**を前提としました。

**開発状況：** Phase 1の基本機能、Phase 2の複数資料比較、Phase 3の経営課題レポート生成機能を実装済み。実データを用いた精度検証と改善を継続しています。

---

## 2. 主な機能

- PDFからのテキスト抽出（ページ番号・見出し構造の保持）
- テキストの正規化と意味のまとまりを考慮したチャンク分割
- Ollama（`qwen3-embedding:0.6b`）による1024次元Embedding生成
- PostgreSQL 17 + pgvector へのベクトル保存およびコサイン距離検索
- **2段階回答生成とPythonによる厳格な根拠検証**
  - **Stage 1：** LLMによる事実・引用の抽出 ＋ Pythonによる原文一致補正・数値整合性チェック
  - **Stage 2：** 検証済みFactからの回答生成 ＋ Pythonによる条件・否定・推量表現の保持検証（不合格時はPython基準回答へフォールバック）
- 出典情報（文書ID・ページ番号・チャンク番号）の明示と、根拠不十分時の回答抑制
- 資料を絞り込んだ横断検索と、複数資料の共通点・相違点・固有点の比較
- 経営課題を調査論点に分解した比較レポートの生成とMarkdownダウンロード

---

## 3. システム構成

### 使用技術

| 分類 | 技術 | 用途 |
|---|---|---|
| 言語 | Python 3.13 | アプリケーション・検索・検証処理 |
| UI | Streamlit | 通常質問・資料比較・経営課題レポート生成、出典表示 |
| LLM実行環境 | Ollama | ローカルLLM・Embeddingの実行 |
| LLM | qwen2.5:3b-instruct | 事実抽出（Stage 1）・回答生成（Stage 2） |
| Embeddingモデル | qwen3-embedding:0.6b | テキストのベクトル化（1024次元） |
| データベース | PostgreSQL 17 + pgvector | チャンク・ベクトルの保存および類似検索 |
| DB接続 | psycopg | PostgreSQLとの接続 |
| PDF処理 | pypdf | PDFからのテキスト抽出 |
| コンテナ | Docker Compose | PostgreSQL環境の構築 |

### RAGの処理フロー

1. **文書取り込み（`app/ingest/`）：** PDFからページ単位でテキストを抽出・正規化し、約500文字（オーバーラップ最大100文字）でチャンク分割後、Embeddingを生成してPostgreSQLへ登録します。
2. **類似検索（`app/retrieval/search_chunks.py`）：** アプリの既定はハイブリッド検索で、日本語文字バイグラムBM25の順位とベクトル順位をRRFで統合します。サイドバーから従来のベクトル検索（pgvectorのコサイン距離演算子 `<=>` と類似度しきい値）にも切り替えられます。
3. **検索後の根拠確認（`app/retrieval/relevance_check.py`）：** ハイブリッド検索の通常質問では、重要語の本文カバー率を確認します。根拠不足の場合は回答生成を行わず、「関連する資料が見つかりませんでした。」と応答します。
4. **2段階回答生成・検証（`app/generation/generate_answer.py`）：**
   - **Stage 1（事実抽出と引用補正）：** JSON Schemaで出力形式を制御しつつ事実と引用を抽出し、LLMが要約・省略した引用をPython側で原文どおりの文へ補正・照合します。
   - **Stage 2（回答生成と検証）：** 関連するFactをグループ化して原文ベースの基準回答（skeleton）を作成したうえでLLMに回答文を生成させ、対象・比較対象・数値の対応や否定・程度・推量表現が損なわれていないかPythonで検証します（不合格時は基準回答へ安全にフォールバック）。

### チャンク分割・データベース仕様

- **チャンク分割：** 基本サイズ約500文字・オーバーラップ最大100文字。ページ跨ぎを行わず、段落・文章・章見出しのまとまりを考慮して分割し、`document_id`・`page_number`・`chunk_number` を付与しています。
- **テーブル構成（`docs/create_tables.sql`）：** `document_chunks` テーブルでチャンク本文（`content`）と1024次元ベクトル（`embedding`）を一元管理しています。

### チャンクサイズ比較（dev 10問による事前検証）

現行のチャンク設定（約500文字・最大100文字重複）の妥当性を確認するため、本番DBとは独立したインメモリ検証スクリプト（`eval/compare_chunk_sizes.py`）で比較を行いました。

- **検証条件**
  - 埋め込みモデル：`qwen3-embedding:0.6b`（1024次元）
  - 検索方式：コサイン類似度による Top-5 検索（ベクトル単体・インメモリ評価）
  - 対象資料：3件／評価対象：`eval/dev_questions.jsonl`（10問・`out_of_scope` を除く対象質問で算出） ※最終測定用の `eval/test_questions.jsonl`（11問）は未参照のまま分離

| チャンクサイズ | 重複文字数 | 総チャンク数 | Recall@5 (dev) | MRR (dev) | 所見 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **300文字** | **60文字** | **100** | **1.000** | **0.619** | 1チャンク内のノイズが少なく、正解チャンクが最も上位にヒット |
| 500文字（現行） | 100文字 | 60 | 1.000 | 0.345 | Top-5再現率は維持。文脈のまとまりとチャンク数のバランス型 |
| 800文字 | 160文字 | 39 | 1.000 | 0.393 | チャンク数は最小だが、1チャンク内の情報過多により上位順位は伸び悩み |

**選定・考察：**
ベクトル単体のインメモリ比較では、**300文字・60文字重複** が最も高い MRR（`0.619`）を記録し、チャンクを細分化するほど検索ノイズを抑えられる傾向が確認できました。一方で、総チャンク数は 60 → 100 へ増加し、文脈の分断リスクや本番のハイブリッド検索・2段階生成（`qwen2.5:3b-instruct`）・根拠検証パイプラインへの影響も考慮する必要があります。そのため今回は現行設定（500文字・最大100文字重複）を維持し、**ハイブリッド検索下での300文字設定の再検証を次フェーズの改善候補**として整理しています。

### 評価・改善実績（ハイブリッド検索 + RRF）

調整用の `docs/evaluations/dev_questions.jsonl` と評価用の `docs/evaluations/test_questions.jsonl` を分離し、評価用データ21問（numeric 5 / comparison 4 / definition 3 / multi_chunk 3 / out_of_scope 6）を `tests/eval_retrieval.py` で自動計測できるようにしました。

`top_k=5`、`threshold=0.55` での評価結果：

| モード | 検索方式 | Recall@5 | MRR | 棄権精度 | 誤棄権率 |
| --- | --- | ---: | ---: | ---: | ---: |
| vector | ベクトル検索単体 | 0.9333 | 0.6022 | 0.5000 | 0.0667 |
| hybrid | ベクトル + キーワード検索 + RRF | 0.9333 | 0.7611 | 0.5000 | 0.0667 |

Recall@5と棄権指標を維持したまま、MRRが **+0.1589** 向上し、正解チャンクの順位付けが改善しました。評価用データでの調整は避け、同じデータ・パラメータで比較してください。

```powershell
python -m tests.eval_retrieval --dataset docs/evaluations/test_questions.jsonl --mode hybrid
```

---

## 4. ディレクトリ構成

    rag-chatbot/
    ├── RAGによる文書検索・回答生成システムの設計と検証_最終提出版.pdf  # 設計・検証レポート（全13ページ）
    ├── README.md                                          # 本ドキュメント
    ├── streamlit_app.py                                   # Streamlit UIエントリポイント
    ├── compose.yaml                                       # PostgreSQL 17 + pgvector コンテナ定義
    ├── requirements.txt                                   # Python依存ライブラリ
    ├── .env.example                                       # 環境変数テンプレート
    ├── .gitignore                                         # Git除外設定
    ├── app/
    │   ├── generation/
    │   │   ├── answer_service.py                           # CRAG判定後の回答生成制御
    │   │   └── generate_answer.py                         # 2段階回答生成・引用補正・根拠検証ロジック
    │   ├── ingest/
    │   │   ├── pdf_reader.py                              # PDFテキスト抽出
    │   │   ├── chunker.py                                 # 正規化・チャンク分割
    │   │   └── embed_chunks.py                            # Embedding生成・DB登録
    │   └── retrieval/
    │       ├── relevance_check.py                         # 検索後の重要語カバー率判定
    │       └── search_chunks.py                           # ベクトル検索・BM25/RRFハイブリッド検索
    ├── data/                                              # 入力PDF・中間出力格納フォルダ（Git管理外）
    ├── docs/
    │   ├── create_tables.sql                              # テーブル・インデックス定義DDL
    │   ├── requirements.md                                # 要件定義メモ
    │   ├── phase3_evaluation.md                           # 評価方針メモ
    │   └── evaluations/                                   # 実機評価ログ
    └── tests/                                             # 単体・結合・評価用テストスクリプト群

---

## 5. 環境構築・起動手順

### 動作前提環境
- Windows 11 / Python 3.13系 / Docker Desktop / Ollama

### ① リポジトリの取得と仮想環境の作成

    git clone https://github.com/masae105/rag-chatbot.git
    cd rag-chatbot
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt

### ② 環境変数の設定

`.env.example` をコピーして `.env` を作成し、`POSTGRES_PASSWORD` と `DATABASE_URL` のパスワード部分を任意の値に変更してください（実際のパスワードはGitHubに公開しないでください）。アプリケーション起動時に `.env` は自動で読み込まれます。

    Copy-Item .env.example .env

PowerShell上で環境変数を設定する場合は以下も実行します。

    $env:DATABASE_URL = "postgresql://rag_user:設定したパスワード@localhost:5433/rag_db"

ローカルLLMの応答待ち時間は `OLLAMA_TIMEOUT`（秒）で変更できます。未設定時は180秒です。

    $env:OLLAMA_TIMEOUT = "240"

ベクトル検索の最低類似度は `SIMILARITY_THRESHOLD`（コサイン類似度、-1〜1）で変更できます。実測結果（資料外: 約0.41〜0.46、資料内: 約0.71〜0.76）を踏まえ、デフォルトを `0.55` にしました。ハイブリッド検索は候補をしきい値で落とさず、検索後のCRAG判定で根拠を確認します。

検索精度は `tests/eval_retrieval.py` で評価できます。既定の `vector` は従来のベクトル検索、`hybrid` はベクトル検索と文字バイグラムBM25をRRF（`k=60`）で統合します。比較時は同じ評価用データセットとパラメータを指定してください。`test_questions.jsonl` は最終評価用として、検索パラメータの調整には使わないでください。

```powershell
python -m tests.eval_retrieval --dataset docs\evaluations\test_questions.jsonl --mode vector
python -m tests.eval_retrieval --dataset docs\evaluations\test_questions.jsonl --mode hybrid
```

棄権判定は既定の `--abstention-mode threshold`（類似度しきい値）に加え、`--abstention-mode crag`（検索後の重要語カバー率）でも評価できます。同じ検索モード・評価データで比較するには、次を実行します。

```powershell
python -m tests.eval_retrieval --dataset docs\evaluations\test_questions.jsonl --mode hybrid --abstention-mode threshold
python -m tests.eval_retrieval --dataset docs\evaluations\test_questions.jsonl --mode hybrid --abstention-mode crag
```

PostgreSQLとOllamaを起動し、次のコードをリポジトリ直下のPython REPLで実行すると、しきい値適用前の上位5候補の類似度・距離と採否を確認できます。しきい値は `.env` の `SIMILARITY_THRESHOLD` で調整できます。

```python
import logging
from app.retrieval.search_chunks import search_chunks

logging.basicConfig(level=logging.INFO)
for question in (
    "従業員100人以下の中小企業におけるDX推進の課題",
    "従業員100人以下の中小企業における海外進出と為替リスク対策を整理したい",
):
    print(f"\n質問: {question}")
    search_chunks(question, limit=10, document_ids=["DOC-001"])
```

### ③ PostgreSQLの起動とテーブル作成

Docker ComposeでPostgreSQL 17 + pgvectorコンテナ（ホスト側ポート `5433`）を起動し、テーブルを作成します。

    docker compose up -d
    Get-Content docs\create_tables.sql -Raw | docker exec -i rag-postgres psql -U rag_user -d rag_db

### ④ Ollamaモデルの準備

Ollamaを起動した状態で、以下の2モデルを取得します。

    ollama pull qwen2.5:3b-instruct
    ollama pull qwen3-embedding:0.6b

### ⑤ PDFの配置とデータ登録

対象PDF（`DOC-001_ipa_dxwp2023-sme.pdf`）を `data/` フォルダに配置し、以下の順で実行します。

**1. PDFからテキストを抽出（確認用 `data/extracted_text.txt` を生成）**

    python -m app.ingest.pdf_reader

**2. チャンク分割（元PDFを読み込み、正規化・分割して `data/chunks.json` を生成）**

    python -m app.ingest.chunker

**3. Embedding生成・DB登録（PostgreSQLへ登録）**

    python -m app.ingest.embed_chunks

既存資料を残したまま別のPDFを追加する場合は、リポジトリ直下から次のように実行します。指定した文書IDの既存チャンクのみを同一トランザクション内で置き換えます。

    python -m app.ingest.embed_chunks --pdf data\xxx.pdf --doc-id DOC-002

### ⑥ アプリケーションの起動

    streamlit run streamlit_app.py

ブラウザに表示されるチャット画面から質問を入力できます。

---

## 6. 複数資料比較・経営課題レポート機能

- **資料比較：** サイドバーで資料を選び、共通点・相違点・資料固有の記載を出典付きで確認できます。
- **経営課題レポート：** テンプレートまたは自由入力の課題を調査論点に分解し、論点ごとの根拠状況を示したMarkdownレポートを生成・ダウンロードできます。資料を選択しない場合は登録資料全体が対象です。

---

## 7. 主な改善・検証実績

- **保守性の改善：** 肥大化していた回答生成ロジックを責務ごとにモジュール分割（事実抽出・引用照合・根拠検証・資料比較・レポート生成）。
- **テスト・品質確認：** 全63件の単体・関連テストが通過。`python -m compileall .` および `git diff --check` のクリアを確認済み。
- **運用性・耐障害性の向上：** `python-dotenv` による `.env` 自動読み込み、`OLLAMA_TIMEOUT` の環境変数化、レポート生成時の論点別タイムアウト継続処理、自由入力の論点語尾整形を実装。
- **検索・棄権精度の改善：**
  - 調整用（`dev_questions.jsonl`）と評価用（`test_questions.jsonl`：全21問）を分離し、`tests/eval_retrieval.py` で自動計測する評価基盤を構築。
  - **ハイブリッド検索（ベクトル検索 + BM25 + RRF）** を導入し、候補抽出時の閾値足切りを外すことで取りこぼし（`T-014`）を解消。
  - **CRAG 的な検索後妥当性判定（`relevance_check.py`）** を実装し、汎用ストップワード（「有無」など）を用いた重要語カバー率・裏付けチェックで惜しい資料外質問をブロック。
- **本番アプリへの組み込みと高速化：** `streamlit_app.py` / `answer_service.py` の既定検索方式を `hybrid` に変更（サイドバーから `vector` への切り替えも可能）。根拠不足と判定された場合は LLM（Ollama）の生成処理をスキップして即座に棄権応答を返すことで、誤回答防止と応答速度向上を両立。

### 評価結果の比較（`test_questions.jsonl`：全21問）

| 構成 | Recall@5 | MRR | 棄権精度 (`abstention_accuracy`) | 誤棄権率 (`false_abstention_rate`) |
| :--- | :---: | :---: | :---: | :---: |
| `vector`（改善前ベースライン） | `0.9333` | `0.6022` | `0.5000` | `0.0667` |
| `hybrid` + `threshold` | **`1.0000`** | **`0.8278`** | `0.5000` | `0.0667` |
| `hybrid` + `crag`（最新） | **`1.0000`** | **`0.8278`** | **`1.0000`** | `0.0667` |

- **今後の課題：** 複合質問の1件（`T-015`）はカバー率 `0.90` だったものの、未一致語（`"専門部署"`）の厳密一致チェックにより安全側へ棄権している。過学習を避けるため固有語の除外は行わず、今後は同義語・表記ゆれの吸収やチャンク構造の改善で対応予定。
- **今後の改善ロードマップ：**
  - **ハイブリッド検索下でのチャンクサイズ再検証：** 本番構成（hybrid検索＋CRAG風関連性チェック）で 300文字設定を評価し、回答品質・引用照合への影響を確認する。
  - **Ragas による回答品質の定量評価：** 現在は検索層（Recall@5, MRR）と棄権判定を定量評価済み。次フェーズとして `Faithfulness`（忠実性）・`Answer Relevancy`（回答の関連性）の自動評価を追加予定。
  - **Docling による文書構造抽出の検証：** 現行の `pypdf` ベース抽出と `Docling` を比較し、表・見出しを含むPDFでの検索精度向上を検証する。
  - **pgvector のベクトル索引（HNSW / IVFFlat）導入：** 現在のデータ規模では索引なしの厳密検索で遅延が小さいため未定義としているが、文書量増加時には `HNSW` 等の索引定義を追加する。

---

## 8. 注意事項

- 本システムは開発・検証段階のプロジェクトです。
- 生成された回答には誤りが含まれる可能性があるため、必ず画面に表示される出典ページ番号をもとに原資料をご確認ください。
- 回答を経営判断や専門家の助言に代わるものとして利用することは想定していません。
- 著作権・利用条件への配慮から、元PDFおよび生成中間データはリポジトリに含めていません。利用する資料の著作権・利用条件を確認したうえで運用してください。

---

## レポート・スライド資料

構築・改善内容（類似度しきい値 `0.55` の実測検証、CLI複数資料対応、比較ロジックの修正など）をまとめたスライド資料です。

- [構築・改善レポート（PowerPoint）](docs/rag_chatbot_report.pptx)