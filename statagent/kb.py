"""課本向量資料庫：兩本開放授權課本切段 → embedding → FAISS 內積搜尋，
再和關鍵字搜尋（TF-IDF）用 RRF 合併成「混合搜尋」：專有名詞（Kruskal-Wallis）靠關鍵字、意思相近靠向量。"""
import json, os, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
MODEL_NAME = "intfloat/multilingual-e5-base"   # 多語模型：中文問題也能找英文課本

class TextbookKB:
    def __init__(self, chunks_path=os.path.join(DATA, "kb_chunks.json"), emb_path=os.path.join(DATA, "kb_emb.npy")):
        from sentence_transformers import SentenceTransformer
        from sklearn.feature_extraction.text import TfidfVectorizer
        import faiss
        self.chunks = json.load(open(chunks_path, encoding="utf8"))
        self.model = SentenceTransformer(MODEL_NAME)
        if os.path.exists(emb_path):
            emb = np.load(emb_path)
        else:   # 第一次：把全部段落轉成向量（Colab GPU 約 1 分鐘），存起來重複使用
            texts = ["passage: " + c["section"] + ". " + c["text"] for c in self.chunks]
            emb = self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
            np.save(emb_path, emb.astype("float32"))
        self.index = faiss.IndexFlatIP(emb.shape[1]); self.index.add(emb.astype("float32"))
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.X = self.tfidf.fit_transform([c["section"] + " " + c["section"] + " " + c["text"] for c in self.chunks])

    def _pack(self, i, s, how):
        c = self.chunks[int(i)]
        return {"id": int(i), "sim": round(float(s), 3), "how": how, "book": c["book"], "chapter": c["chapter"],
                "section": c["section"], "url": c["url"], "text": c["text"]}

    def search(self, query, k=4, mode="hybrid"):
        q = self.model.encode(["query: " + query], normalize_embeddings=True).astype("float32")
        dsims, dids = self.index.search(q, 30)
        if mode == "dense": return [self._pack(i, s, "向量") for s, i in zip(dsims[0][:k], dids[0][:k])]
        ks = (self.X @ self.tfidf.transform([query]).T).toarray().ravel()
        kids = ks.argsort()[::-1][:30]
        # Reciprocal Rank Fusion：兩種排名各給 1/(60+rank) 分
        score, sim = {}, {}
        for r, (i, s) in enumerate(zip(dids[0], dsims[0])):
            score[int(i)] = score.get(int(i), 0) + 1/(60 + r); sim[int(i)] = float(s)
        for r, i in enumerate(kids):
            if ks[i] <= 0: break
            score[int(i)] = score.get(int(i), 0) + 1/(60 + r); sim.setdefault(int(i), float(ks[i]))
        top = sorted(score, key=score.get, reverse=True)[:k]
        return [self._pack(i, sim[i], "混合") for i in top]

    def get(self, i):
        return self._pack(i, 1.0, "方法卡片")
