import os
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from app.retrieval.search_chunks import list_document_ids, search_chunks


class SearchChunksTests(unittest.TestCase):
    def run_search(self, document_ids=None):
        cursor = MagicMock()
        connection = MagicMock()
        connection.__enter__.return_value = connection
        connection.cursor.return_value.__enter__.return_value = cursor

        psycopg = types.ModuleType("psycopg")
        psycopg.connect = MagicMock(return_value=connection)
        psycopg.Error = type("PsycopgError", (Exception,), {})

        pgvector = types.ModuleType("pgvector")
        pgvector.__path__ = []
        pgvector.Vector = lambda values: ("vector", tuple(values))

        pgvector_psycopg = types.ModuleType("pgvector.psycopg")
        pgvector_psycopg.register_vector = MagicMock()
        pgvector.psycopg = pgvector_psycopg

        modules = {
            "psycopg": psycopg,
            "pgvector": pgvector,
            "pgvector.psycopg": pgvector_psycopg,
        }
        kwargs = {}
        if document_ids is not None:
            kwargs["document_ids"] = document_ids

        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"}),
            patch(
                "app.retrieval.search_chunks.get_embeddings",
                return_value=[[0.25, 0.75]],
            ),
        ):
            results = search_chunks("question", limit=5, **kwargs)

        return cursor, results

    def test_none_keeps_unfiltered_distance_query(self):
        cursor, _ = self.run_search()

        query, parameters = cursor.execute.call_args.args
        self.assertIn("FROM document_chunks", query)
        self.assertNotIn("WHERE document_id", query)
        self.assertEqual(
            parameters,
            (("vector", (0.25, 0.75)), ("vector", (0.25, 0.75)), 5),
        )

    def test_document_ids_filter_single_document(self):
        cursor, _ = self.run_search(["doc-1"])

        query, parameters = cursor.execute.call_args.args
        self.assertIn("WHERE document_id = ANY(%s)", query)
        self.assertEqual(
            parameters,
            (("vector", (0.25, 0.75)), ["doc-1"], ("vector", (0.25, 0.75)), 5),
        )

    def test_multiple_documents_are_balanced_by_rank(self):
        cursor, _ = self.run_search(["doc-1", "doc-2"])

        query, parameters = cursor.execute.call_args.args
        self.assertIn("PARTITION BY document_id", query)
        self.assertIn("ORDER BY document_rank ASC", query)
        self.assertIn("WHERE balanced_rank <= %s", query)
        self.assertEqual(
            parameters,
            (("vector", (0.25, 0.75)), ["doc-1", "doc-2"], 5),
        )

    def test_empty_document_ids_returns_without_embedding_or_database(self):
        with patch("app.retrieval.search_chunks.get_embeddings") as get_embeddings:
            self.assertEqual(search_chunks("question", document_ids=[]), [])

        get_embeddings.assert_not_called()

    def test_document_ids_must_be_a_list_of_strings(self):
        with self.assertRaises(ValueError):
            search_chunks("question", document_ids=["doc-1", 2])

    def test_list_document_ids_returns_empty_when_database_url_is_missing(self):
        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            self.assertEqual(list_document_ids(), [])

    def test_list_document_ids_returns_sorted_database_values(self):
        cursor = MagicMock()
        cursor.fetchall.return_value = [("DOC-A",), ("DOC-B",)]
        connection = MagicMock()
        connection.__enter__.return_value = connection
        connection.cursor.return_value.__enter__.return_value = cursor
        psycopg = types.ModuleType("psycopg")
        psycopg.connect = MagicMock(return_value=connection)
        psycopg.Error = type("PsycopgError", (Exception,), {})

        with (
            patch.dict(sys.modules, {"psycopg": psycopg}),
            patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"}),
        ):
            self.assertEqual(list_document_ids(), ["DOC-A", "DOC-B"])

        self.assertIn("SELECT DISTINCT document_id", cursor.execute.call_args.args[0])

    def test_list_document_ids_returns_empty_on_database_error(self):
        psycopg = types.ModuleType("psycopg")
        psycopg.Error = type("PsycopgError", (Exception,), {})
        psycopg.connect = MagicMock(side_effect=psycopg.Error("unavailable"))

        with (
            patch.dict(sys.modules, {"psycopg": psycopg}),
            patch.dict(os.environ, {"DATABASE_URL": "postgresql://test"}),
        ):
            self.assertEqual(list_document_ids(), [])


if __name__ == "__main__":
    unittest.main()
