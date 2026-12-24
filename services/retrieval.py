# services/retrieval.py
"""混合檢索：以 RRF（Reciprocal Rank Fusion）融合 BM25 關鍵字排名與向量語意排名。"""
import re

from rank_bm25 import BM25Okapi

RRF_K = 60
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list:
    """英數字以單字為單位；中文沒有空格，切成雙字詞（bigram）供 BM25 比對。"""
    tokens = []
    for chunk in _TOKEN_PATTERN.findall(text.lower()):
        if chunk[0].isascii() or len(chunk) == 1:
            tokens.append(chunk)
        else:
            tokens.extend(chunk[i:i + 2] for i in range(len(chunk) - 1))
    return tokens


def bm25_rank(query: str, documents: dict) -> list:
    """回傳依 BM25 分數由高到低排序的文件 id，不含分數未大於 0 的文件。"""
    ids = list(documents)
    corpus = [tokenize(documents[doc_id]) for doc_id in ids]
    if not any(corpus):
        return []
    scores = BM25Okapi(corpus).get_scores(tokenize(query))
    ranked = sorted(zip(ids, scores), key=lambda pair: pair[1], reverse=True)
    return [doc_id for doc_id, score in ranked if score > 0]


def hybrid_rank(query: str, documents: dict, vector_ids: list, top_k: int = 3) -> list:
    """融合兩種排名，回傳前 top_k 筆文件 id。

    documents: {文件 id: 全文}，即本次抓取的新聞
    vector_ids: 向量檢索結果的文件 id，依相似度由高到低排序
    """
    # 向量庫可能留有先前寫入的舊新聞，只保留本次抓取的文件
    vector_ranking = [doc_id for doc_id in vector_ids if doc_id in documents]
    fused = {}
    for ranking in (vector_ranking, bm25_rank(query, documents)):
        for rank, doc_id in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(fused, key=fused.get, reverse=True)[:top_k]
