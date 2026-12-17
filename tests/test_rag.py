import os
import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request

import rag


class RAGTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.original_data_dir = rag.DATA_DIR
        self.original_database_path = rag.DATABASE_PATH
        rag.DATA_DIR = Path(self.temporary_directory.name)
        rag.DATABASE_PATH = rag.DATA_DIR / "test.sqlite3"

    def tearDown(self) -> None:
        rag.DATA_DIR = self.original_data_dir
        rag.DATABASE_PATH = self.original_database_path
        self.temporary_directory.cleanup()

    def test_local_api_base_rejects_non_loopback_hosts(self) -> None:
        with patch.dict(os.environ, {"RAG_TEST_URL": "http://127.0.0.1:8000/v1"}, clear=False):
            self.assertEqual(rag.local_api_base("RAG_TEST_URL"), "http://127.0.0.1:8000/v1")
        with patch.dict(os.environ, {"RAG_TEST_URL": "https://example.com/v1"}, clear=False):
            with self.assertRaises(rag.RAGError):
                rag.local_api_base("RAG_TEST_URL")

    def test_guide_parser_ignores_navigation_and_footer(self) -> None:
        parser = rag.GuideParser()
        parser.feed(
            "<header><p>Site nav</p></header><main><h1 id='install'>Install Edge Pack</h1>"
            "<p>TUI and CLI use the same package resolution.</p></main><footer><p>Legal footer</p></footer>"
        )
        parser.close()
        parser.flush_block()
        combined = " ".join(block[2] for block in parser.blocks)
        self.assertIn("Install Edge Pack", combined)
        self.assertIn("same package resolution", combined)
        self.assertNotIn("Site nav", combined)
        self.assertNotIn("Legal footer", combined)

    def test_guide_chunks_keep_heading_anchor_and_link(self) -> None:
        long_paragraph = "Prerequisite detail " * 180
        _, chunks = rag.parse_guide(
            "<main><h1 id='requirements'>System Requirements</h1>"
            f"<p>{long_paragraph}</p>"
            "<p>See <a href='https://docs.example.test/requirements.html'>system requirements</a>.</p>"
            "</main>",
            "2026-11-17",
        )
        self.assertGreaterEqual(len(chunks), 2)
        self.assertTrue(all(chunk.locator == "#requirements" for chunk in chunks))
        self.assertTrue(any("https://docs.example.test/requirements.html" in chunk.content for chunk in chunks))

    def test_search_returns_cited_fts_match(self) -> None:
        connection = rag.open_database()
        with connection:
            source_cursor = connection.execute(
                "INSERT INTO sources(uri, kind, version, indexed_at) VALUES (?, ?, ?, ?)",
                ("https://github.com/open-edge-platform/edge-pack/blob/abc/README.md", "repository", "commit abc", "now"),
            )
            chunk_cursor = connection.execute(
                """INSERT INTO chunks(source_id, ordinal, title, locator, content, content_hash)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (source_cursor.lastrowid, 0, "Install", "https://github.com/open-edge-platform/edge-pack/blob/abc/README.md#L1-L4", "The TUI installer supports Edge Pack profiles.", "hash"),
            )
            connection.execute(
                "INSERT INTO chunks_fts(rowid, title, content) VALUES (?, ?, ?)",
                (chunk_cursor.lastrowid, "Install", "The TUI installer supports Edge Pack profiles."),
            )
        connection.close()
        with patch.dict(os.environ, {"RAG_EMBEDDING_BASE_URL": ""}, clear=False):
            results, mode = rag.search_chunks("TUI installer profiles")
        self.assertEqual(mode, "lexical")
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["citation"].endswith("#L1-L4"))

    def test_fts_query_tokens_are_quoted(self) -> None:
        self.assertEqual(rag.tokenize_query("Ubuntu 24.04 apt-get"), ["Ubuntu", "24.04", "apt-get"])

    def test_generation_adds_source_markers_if_model_omits_them(self) -> None:
        sources = [{"title": "Install", "citation": "https://example.test/install", "version": "commit abc", "content": "TUI, CLI, APT"}]
        with patch.dict(os.environ, {"RAG_CHAT_BASE_URL": "http://127.0.0.1:11434/v1"}, clear=False):
            with patch.object(rag, "api_model_name", return_value="llama3.2:3b"):
                with patch.object(rag, "api_json", return_value={"choices": [{"message": {"content": "Edge Pack provides three installation methods."}}]}):
                    answer = rag.generate_answer("Which methods?", sources)
        self.assertIn("Sources: [S1]", answer)

    def test_cloud_provider_sends_retrieved_context_with_bearer_auth(self) -> None:
        sources = [{
            "title": "Install",
            "citation": "https://example.test/install#L1-L5",
            "version": "commit abc",
            "content": "Edge Pack has TUI, CLI, and APT installation methods.",
        }]
        opener = unittest.mock.MagicMock()
        opener.open.return_value.__enter__.return_value = BytesIO(b'{"answer":"It provides TUI, CLI, and APT. [S1]"}')
        with patch.dict(os.environ, {"GNAI_TOKEN": "test-token"}, clear=False):
            with patch.object(rag, "build_opener", return_value=opener):
                answer = rag.generate_answer("Which methods?", sources, "gnai")
        request = opener.open.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, rag.GNAI_CHAT_URL)
        self.assertEqual(request.get_header("Authorization"), "Bearer test-token")
        self.assertIn("Which methods?", payload["question"])
        self.assertIn("https://example.test/install#L1-L5", payload["question"])
        self.assertIn("[S1]", answer)

    def test_cloud_provider_requires_token_and_local_remains_default(self) -> None:
        settings = {
            "RAG_CHAT_BASE_URL": "http://127.0.0.1:8000/v1",
            "RAG_CHAT_PROVIDER": "local",
            "GNAI_TOKEN": "",
        }
        with patch.dict(os.environ, settings, clear=False):
            self.assertEqual(rag.default_chat_provider(), "local")
            self.assertEqual([provider["id"] for provider in rag.available_chat_providers()], ["local"])
            with self.assertRaisesRegex(rag.RAGError, "GNAI_TOKEN"):
                rag.resolve_chat_provider("gnai")

    def test_cloud_option_is_visible_but_disabled_without_token(self) -> None:
        settings = {
            "RAG_CHAT_BASE_URL": "http://127.0.0.1:8000/v1",
            "GNAI_TOKEN": "",
        }
        with patch.dict(os.environ, settings, clear=False):
            options = {option["id"]: option for option in rag.chat_provider_options()}
        self.assertTrue(options["local"]["enabled"])
        self.assertFalse(options["gnai"]["enabled"])
        self.assertIn("GNAI_TOKEN", options["gnai"]["label"])

    def test_cloud_redirects_are_rejected(self) -> None:
        handler = rag.RejectRedirectHandler()
        request = Request(rag.GNAI_CHAT_URL)
        self.assertIsNone(handler.redirect_request(request, None, 302, "Found", {}, "https://other.example.test/chat"))


if __name__ == "__main__":
    unittest.main()