"""課本向量資料庫：兩本開放授權課本切段 → embedding → FAISS 內積搜尋。"""
import json, os, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data")
MODEL_NAME = "intfloat/multilingual-e5-base"   # 多語模型：中文問題也能找英文課本

class TextbookKB:
    def __init__(self, chunks_path=os.path.join(DATA, "kb_chunks.json"), emb_path=os.path.join(DATA, "kb_emb.npy")):
        from sentence_transformers import SentenceTransformer
        import faiss
        self.chunks = json.load(open(chunks_path, encoding="utf8"))
        self.model = SentenceTransformer(MODEL_NAME)
        if os.path.exists(emb_path):
            emb = np.load(emb_path)
        else:   # 第一次：把 1,589 段全部轉成向量（Colab GPU 約 1 分鐘），存起來之後重複使用
            texts = ["passage: " + c["section"] + ". " + c["text"] for c in self.chunks]
            emb = self.model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
            np.save(emb_path, emb.astype("float32"))
        self.index = faiss.IndexFlatIP(emb.shape[1]); self.index.add(emb.astype("float32"))

    def search(self, query, k=4):
        q = self.model.encode(["query: " + query], normalize_embeddings=True).astype("float32")
        sims, ids = self.index.search(q, k)
        out = []
        for s, i in zip(sims[0], ids[0]):
            c = self.chunks[int(i)]
            out.append({"id": int(i), "sim": round(float(s), 3), "book": c["book"], "chapter": c["chapter"],
                        "section": c["section"], "url": c["url"], "text": c["text"]})
        return out
