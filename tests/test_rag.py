from __future__ import annotations

import unittest

from rag import Passage, chunk_text, cosine_similarity, keyword_ranking, retrieve


class ChunkingTests(unittest.TestCase):
    def test_markdown_headings_create_separate_passages_with_locations(self) -> None:
        text = "# Handbook\n\nIntro text.\n\n## Leave\n\nRequest five days ahead.\n\n## Equipment\n\nReport a broken laptop."

        passages = chunk_text(text, source="guide.md")

        self.assertEqual([passage.section for passage in passages], ["Handbook", "Leave", "Equipment"])
        self.assertIn("Request five days ahead.", passages[1].text)
        self.assertNotIn("broken laptop", passages[1].text)
        self.assertEqual((passages[1].line_start, passages[1].line_end), (7, 7))
        self.assertEqual(passages[1].source, "guide.md")

    def test_long_paragraph_is_split_without_losing_words(self) -> None:
        words = [f"word{index}" for index in range(100)]
        passages = chunk_text(" ".join(words), source="notes.txt", max_chars=200)

        self.assertGreater(len(passages), 1)
        self.assertEqual(" ".join(" ".join(p.text for p in passages).split()), " ".join(words))


class RetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.passages = [
            Passage("handbook.md", 1, "Equipment", 1, 2, "For laptop support include the device asset tag in the IT ticket."),
            Passage("handbook.md", 2, "Travel", 4, 5, "Submit travel expenses within thirty days after a trip."),
        ]

    def test_bm25_ranks_relevant_passage_first(self) -> None:
        ranking = keyword_ranking("laptop asset tag", self.passages)

        self.assertEqual(self.passages[ranking[0][0]].section, "Equipment")
        self.assertGreater(ranking[0][1], 0)

    def test_unmatched_keyword_query_returns_no_candidates(self) -> None:
        self.assertEqual(retrieve("parental benefits", self.passages), [])

    def test_cosine_similarity(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 1]), 2**-0.5)
        self.assertEqual(cosine_similarity([0, 0], [1, 0]), 0)
        with self.assertRaises(ValueError):
            cosine_similarity([1, 0], [1])

    def test_semantic_retrieval_uses_vector_similarity(self) -> None:
        matches = retrieve(
            "broken computer",
            self.passages,
            top_k=1,
            mode="semantic",
            query_embedding=[1.0, 0.0],
            passage_embeddings=[[0.9, 0.1], [0.0, 1.0]],
        )

        self.assertEqual(matches[0][0].section, "Equipment")

    def test_hybrid_fusion_combines_rankings(self) -> None:
        matches = retrieve(
            "laptop asset tag",
            self.passages,
            top_k=2,
            mode="hybrid",
            query_embedding=[0.0, 1.0],
            passage_embeddings=[[0.0, 1.0], [1.0, 0.0]],
        )

        self.assertEqual({passage.section for passage, _ in matches}, {"Equipment", "Travel"})
        self.assertGreater(matches[0][1], matches[1][1])

    def test_hybrid_does_not_reward_a_weak_single_word_match(self) -> None:
        passages = [
            Passage("guide.md", 1, "Time off", 1, 2, "Report planned time away to your manager."),
            Passage("guide.md", 2, "Equipment", 4, 5, "For a broken laptop, open an IT support ticket."),
        ]

        matches = retrieve(
            "How should I report when my work computer stops functioning?",
            passages,
            top_k=2,
            mode="hybrid",
            query_embedding=[1.0, 0.0],
            passage_embeddings=[[0.0, 1.0], [1.0, 0.0]],
        )

        self.assertEqual(matches[0][0].section, "Equipment")


if __name__ == "__main__":
    unittest.main()
