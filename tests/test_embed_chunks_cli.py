import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.ingest.chunker import build_chunks
from app.ingest.embed_chunks import main, save_chunks


class EmbedChunksCliTests(unittest.TestCase):
    def test_pdf_arguments_create_chunks_with_requested_document_id(self):
        page = MagicMock()
        page.extract_text.return_value = "海外進出の課題を整理します。"
        reader = MagicMock(pages=[page])

        with patch("app.ingest.chunker.PdfReader", return_value=reader) as pdf_reader:
            chunks = build_chunks(Path("input.pdf"), "DOC-002")

        pdf_reader.assert_called_once_with(Path("input.pdf"))
        self.assertEqual(chunks[0]["document_id"], "DOC-002")
        self.assertEqual(chunks[0]["page_number"], 1)
        self.assertEqual(chunks[0]["chunk_index"], 1)

    def test_cli_adds_pdf_chunks_without_replacing_other_document_ids(self):
        chunks = [
            {
                "document_id": "DOC-002",
                "page_number": 1,
                "chunk_index": 1,
                "text": "追加資料の本文。",
            }
        ]
        embeddings = [[0.1, 0.2]]
        pdf_path = Path("data/second.pdf").resolve()

        with (
            patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"}),
            patch("app.ingest.embed_chunks.build_chunks", return_value=chunks) as build,
            patch(
                "app.ingest.embed_chunks.get_embeddings",
                return_value=embeddings,
            ),
            patch("app.ingest.embed_chunks.save_chunks", return_value=1) as save,
        ):
            main(["--pdf", "data/second.pdf", "--doc-id", "DOC-002"])

        build.assert_called_once_with(pdf_path, "DOC-002")
        save.assert_called_once_with(chunks, embeddings, "postgresql://test")

    def test_default_cli_still_loads_existing_doc001_chunks(self):
        chunks = [
            {
                "document_id": "DOC-001",
                "page_number": 1,
                "chunk_index": 1,
                "text": "既存資料の本文。",
            }
        ]
        project_root = Path(__file__).resolve().parents[1]
        input_path = project_root / "data" / "chunks.json"

        with (
            patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"}),
            patch("app.ingest.embed_chunks.load_chunks", return_value=chunks) as load,
            patch(
                "app.ingest.embed_chunks.get_embeddings",
                return_value=[[0.1, 0.2]],
            ),
            patch("app.ingest.embed_chunks.save_chunks", return_value=1),
        ):
            main([])

        load.assert_called_once_with(input_path)

    def test_save_chunks_deletes_only_document_ids_in_the_input(self):
        cursor = MagicMock()
        connection = MagicMock()
        connection.__enter__.return_value = connection
        connection.cursor.return_value.__enter__.return_value = cursor

        psycopg = types.ModuleType("psycopg")
        psycopg.connect = MagicMock(return_value=connection)
        psycopg.Error = type("PsycopgError", (Exception,), {})

        pgvector = types.ModuleType("pgvector")
        pgvector.__path__ = []
        pgvector_psycopg = types.ModuleType("pgvector.psycopg")
        pgvector_psycopg.register_vector = MagicMock()
        pgvector.psycopg = pgvector_psycopg

        chunks = [
            {
                "document_id": "DOC-002",
                "page_number": 1,
                "chunk_index": 1,
                "text": "追加資料の本文。",
            }
        ]
        with patch.dict(
            sys.modules,
            {
                "psycopg": psycopg,
                "pgvector": pgvector,
                "pgvector.psycopg": pgvector_psycopg,
            },
        ):
            inserted_count = save_chunks(chunks, [[0.1, 0.2]], "postgresql://test")

        self.assertEqual(inserted_count, 1)
        cursor.execute.assert_called_once_with(
            "DELETE FROM document_chunks WHERE document_id = %s",
            ("DOC-002",),
        )
        cursor.executemany.assert_called_once()


if __name__ == "__main__":
    unittest.main()
