from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ask_docs import answer_question
from rag import Passage


class AnswerQuestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.docs_dir = Path(tempfile.gettempdir()) / "local-rag-lab-test-docs"
        self.passage = Passage(
            "sample.md",
            1,
            "Time off",
            3,
            4,
            "Request planned time off from your manager five working days ahead.",
        )

    @patch("ask_docs.chat_json")
    @patch("ask_docs.load_documents")
    def test_answer_contains_validated_citation_and_source_location(
        self, load_documents_mock, chat_json_mock
    ) -> None:
        load_documents_mock.return_value = [self.passage]
        chat_json_mock.return_value = {
            "answer": "Request planned time off five working days ahead.",
            "insufficient_evidence": False,
            "citations": ["S1: Time off"],
        }

        result = answer_question("planned time off notice", self.docs_dir)

        self.assertEqual(result["citations"], ["S1"])
        self.assertIn("[S1]", result["answer"])
        self.assertEqual(result["sources"][0]["lines"], {"start": 3, "end": 4})
        self.assertEqual(result["sources"][0]["section"], "Time off")

    @patch("ask_docs.chat_json")
    @patch("ask_docs.load_documents")
    def test_no_keyword_match_abstains_without_calling_model(
        self, load_documents_mock, chat_json_mock
    ) -> None:
        load_documents_mock.return_value = [self.passage]

        result = answer_question("annual bonus amount", self.docs_dir)

        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["sources"], [])
        chat_json_mock.assert_not_called()

    @patch("ask_docs.chat_json")
    @patch("ask_docs.load_documents")
    def test_unknown_model_citation_is_rejected(self, load_documents_mock, chat_json_mock) -> None:
        load_documents_mock.return_value = [self.passage]
        chat_json_mock.return_value = {
            "answer": "The answer is in the policy.",
            "insufficient_evidence": False,
            "citations": ["S2"],
        }

        with self.assertRaisesRegex(RuntimeError, "unknown citation label"):
            answer_question("planned time off notice", self.docs_dir)

    @patch("ask_docs.chat_json")
    @patch("ask_docs.cached_embeddings")
    @patch("ask_docs.load_documents")
    def test_embeddinggemma_receives_query_and_section_prefixes(
        self, load_documents_mock, embeddings_mock, chat_json_mock
    ) -> None:
        load_documents_mock.return_value = [self.passage]
        embeddings_mock.return_value = [[1.0, 0.0], [1.0, 0.0]]
        chat_json_mock.return_value = {
            "answer": "Ask five working days in advance. [S1]",
            "insufficient_evidence": False,
            "citations": ["S1"],
        }

        answer_question(
            "How early should I ask?",
            self.docs_dir,
            retrieval_mode="semantic",
            embedding_model="embeddinggemma",
        )

        embeddings_mock.assert_called_once_with(
            [
                "task: search result | query: How early should I ask?",
                "title: Time off | text: Request planned time off from your manager five working days ahead.",
            ],
            model="embeddinggemma",
        )

    @patch("ask_docs.chat_json")
    @patch("ask_docs.load_documents")
    def test_insufficient_evidence_discards_unsupported_generation(
        self, load_documents_mock, chat_json_mock
    ) -> None:
        load_documents_mock.return_value = [self.passage]
        chat_json_mock.return_value = {
            "answer": "You should notify your manager immediately.",
            "insufficient_evidence": True,
            "citations": ["S1"],
        }

        result = answer_question("planned time off notice", self.docs_dir)

        self.assertTrue(result["insufficient_evidence"])
        self.assertEqual(result["citations"], [])
        self.assertEqual(
            result["answer"],
            "The retrieved passages do not provide enough evidence to answer this question.",
        )


if __name__ == "__main__":
    unittest.main()
