"""現行の PDF テキスト抽出と Docling (Markdown 抽出) を比較する独立検証スクリプト。

本番 DB・既存の取り込み処理・単体テストには影響しません。
docling が未インストールでも、このファイル自体はインポート/参照してもエラーになりません。

使用例:
    pip install docling
    python eval/compare_docling.py --pdf data/sample.pdf --max-pages 3 --save-dir eval/docling_out
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path


def extract_current_pdf(pdf_path: Path, max_pages: int | None = None) -> tuple[str, str]:
    """現行環境にある PDF ライブラリ（pypdf / fitz）でテキスト抽出する。"""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(str(pdf_path))
        pages = range(len(doc)) if max_pages is None else range(min(max_pages, len(doc)))
        texts = [doc[i].get_text("text") for i in pages]
        doc.close()
        return "\n\n".join(texts), "PyMuPDF (fitz)"
    except ImportError:
        pass

    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        pages = reader.pages if max_pages is None else reader.pages[:max_pages]
        texts = [(p.extract_text() or "") for p in pages]
        return "\n\n".join(texts), "pypdf"
    except ImportError:
        pass

    raise RuntimeError("PyMuPDF (fitz) または pypdf が見つかりませんでした。")


def extract_docling_markdown(pdf_path: Path) -> str:
    """Docling で PDF を Markdown 形式へ変換する。"""
    try:
        from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as exc:
        raise RuntimeError(
            "docling がインストールされていません。\n"
            "  pip install docling\n"
            "を実行してから再実行してください。"
        ) from exc

    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(backend=PyPdfiumDocumentBackend)
        }
    )
    result = converter.convert(str(pdf_path))
    return result.document.export_to_markdown()


def summarize(text: str) -> dict[str, int]:
    """抽出結果の簡易指標（文字数・行数・Markdown見出し数・表らしい行数）を返す。"""
    lines = text.splitlines()
    heading_lines = sum(1 for ln in lines if re.match(r"^\s{0,3}#{1,6}\s+\S", ln))
    table_lines = sum(1 for ln in lines if ln.count("|") >= 2)
    return {
        "chars": len(text),
        "lines": len(lines),
        "heading_lines": heading_lines,
        "table_lines": table_lines,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="現行 PDF 抽出と Docling 抽出の比較検証")
    parser.add_argument("--pdf", type=Path, required=True, help="比較対象の PDF ファイルパス")
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="現行抽出で読み込む先頭ページ数（未指定なら全ページ）",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="抽出結果をファイル保存するディレクトリ（任意）",
    )
    args = parser.parse_args()

    pdf_path: Path = args.pdf
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF が見つかりません: {pdf_path}")

    print(f"対象 PDF: {pdf_path}")

    # 1. 現行抽出
    t0 = time.perf_counter()
    current_text, current_lib = extract_current_pdf(pdf_path, max_pages=args.max_pages)
    current_sec = time.perf_counter() - t0
    current_stats = summarize(current_text)

    # 2. Docling 抽出
    t1 = time.perf_counter()
    docling_text = extract_docling_markdown(pdf_path)
    docling_sec = time.perf_counter() - t1
    docling_stats = summarize(docling_text)

    print("\n=== 比較サマリー ===")
    print(f"{'項目':<18} {'現行 (' + current_lib + ')':>24} {'Docling (Markdown)':>22}")
    print("-" * 66)
    print(f"{'処理時間 (秒)':<18} {current_sec:>24.2f} {docling_sec:>22.2f}")
    print(f"{'文字数':<18} {current_stats['chars']:>24} {docling_stats['chars']:>22}")
    print(f"{'行数':<18} {current_stats['lines']:>24} {docling_stats['lines']:>22}")
    print(f"{'見出し行 (#)':<18} {current_stats['heading_lines']:>24} {docling_stats['heading_lines']:>22}")
    print(f"{'表らしい行 (|)':<18} {current_stats['table_lines']:>24} {docling_stats['table_lines']:>22}")

    if args.save_dir is not None:
        args.save_dir.mkdir(parents=True, exist_ok=True)
        (args.save_dir / f"{pdf_path.stem}_current.txt").write_text(current_text, encoding="utf-8")
        (args.save_dir / f"{pdf_path.stem}_docling.md").write_text(docling_text, encoding="utf-8")
        print(f"\n抽出結果を保存しました: {args.save_dir}")


if __name__ == "__main__":
    main()