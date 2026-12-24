import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.retrieval import bm25_rank, hybrid_rank, tokenize

DOCS = {
    "a": "鴻海產能利用率提升，市場接單暢旺",
    "b": "今日天氣晴朗適合出遊",
    "c": "鴻海 AI 伺服器出貨成長",
    "d": "央行宣布利率維持不變",
    "e": "職棒總冠軍賽今晚開打",
}


class RetrievalTest(unittest.TestCase):
    def test_tokenize_mixed_text(self):
        self.assertEqual(tokenize("鴻海AI伺服器 2317"), ["鴻海", "ai", "伺服", "服器", "2317"])

    def test_bm25_prefers_keyword_match(self):
        self.assertEqual(bm25_rank("鴻海產能利用率", DOCS)[0], "a")

    def test_bm25_changes_vector_order(self):
        self.assertEqual(hybrid_rank("產能利用率", DOCS, ["b", "a", "c"], top_k=2), ["a", "b"])

    def test_stale_vector_ids_are_dropped(self):
        self.assertNotIn("old", hybrid_rank("鴻海", DOCS, ["old", "c"]))

    def test_falls_back_to_vector_order(self):
        self.assertEqual(hybrid_rank("zzz", DOCS, ["b", "c"]), ["b", "c"])

    def test_empty_documents(self):
        self.assertEqual(hybrid_rank("鴻海", {}, ["old"]), [])


if __name__ == "__main__":
    unittest.main()
