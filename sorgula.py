#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sorgula.py -- Güncellenmiş sürüm (indeksle.py v4.0 ile uyumlu)
Amaç: ChromaDB'de saklanan video olaylarını çokdilli doğal dil sorgularıyla aramak,
      "ne zaman geçti?" tarzı sorulara kısaca yanıt verebilmek ve sonuçları
      güvenilirlik (distance) eşiğine göre filtrelemek.
Not: Query modeli indeksle.py ile aynı model olmalıdır.
"""

import time
import sys
import re
from typing import List

import chromadb
from sentence_transformers import SentenceTransformer


DB_PATH = "./chroma_db_storage"
COLLECTION_NAME = "video_events"

QUERY_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
QUERY_DEVICE = "cpu"

N_RESULTS = 5
DISTANCE_THRESHOLD = 1.00  # Eşiği biraz daha sıkılaştıralım (0.0: aynı, 2.0: farklı)


NE_ZAMAN_PATTERNS = [r"ne zaman", r"hangi saniye", r"kaçıncı saniye", r"hangi dakika", r"hangi zaman"]
KAÇ_PATTERN = r"\bkaç\b|\bkaç tane\b"


def pretty_time(s: float) -> str:
    """Saniye cinsinden zamanı mm:ss.mmm formatına çevir."""
    ms = int((s - int(s)) * 1000)
    m = int(s // 60)
    sec = int(s % 60)
    return f"{m:02d}:{sec:02d}.{ms:03d}"

def detect_intent(query: str) -> str:
    q = query.lower()
    for p in NE_ZAMAN_PATTERNS:
        if re.search(p, q):
            return "when"
    if re.search(KAÇ_PATTERN, q):
        return "count"
    return "general"


print("--- 'GÖRSEL HAFIZA' SORGULAYICI (Güncel) BAŞLATILDI ---")

try:
    print(f"[MODEL] Sorgu modeli ({QUERY_MODEL_NAME}) yükleniyor...")
    query_model = SentenceTransformer(QUERY_MODEL_NAME, device=QUERY_DEVICE)
    print("[MODEL] Sorgu modeli yüklendi.")
except Exception as e:
    print(f"[HATA] Sorgu modeli yüklenemedi: {e}")
    sys.exit(1)

try:
    client = chromadb.PersistentClient(path=DB_PATH)
    # get_or_create_collection daha güvenlidir. Koleksiyon yoksa hata vermek yerine oluşturur.
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    count = collection.count()
    print(f"[DB] ChromaDB'ye bağlanıldı. '{COLLECTION_NAME}' koleksiyonunda {count} kayıt var.")
except Exception as e:
    print(f"[HATA] ChromaDB koleksiyonu bulunamadı: {e}")
    print("-> Önce indeksle.py ile veri oluşturduğunuzdan emin olun.")
    sys.exit(1)

print("\n--- Sorgulamaya Hazır ---")
print("Örnek: 'kırmızı araba ne zaman geçti?', 'polis arabası', 'kaç adet ambulans geçti?'\n")


while True:
    try:
        soru = input("Soru (Çıkmak için 'q'): ").strip()
    except (KeyboardInterrupt, EOFError):
        print("\nÇıkılıyor...")
        break

    if not soru:
        continue
    if soru.lower() == 'q':
        break

    intent = detect_intent(soru)
    print(f"  -> Algılanan amaç: {intent}")

    # vektör üretimi
    t0 = time.time()
    query_emb = query_model.encode(soru, convert_to_numpy=True).tolist()
    print(f"  -> Sorgu vektöre çevrildi ({time.time()-t0:.2f}s).")

    # ChromaDB sorgusu
    try:
        t0 = time.time()
        results = collection.query(
            query_embeddings=[query_emb],
            n_results=N_RESULTS,
            include=["metadatas", "distances"] # 'ids' genellikle gerekmez
        )
        elapsed = time.time() - t0
        print(f"  -> Hafızada arama tamamlandı ({elapsed:.2f}s).")
    except Exception as e:
        print(f"[HATA] ChromaDB sorgu hatası: {e}")
        continue

    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    if not metas:
        print("  -> Bu sorguya uygun anlamlı bir olay bulunamadı.")
        continue

    # --- YENİ SONUÇ İŞLEME MANTIĞI (v5.4 uyumlu) ---
    
    # 1. Güvenilir sonuçları filtrele ve topla
    filtered_results = []
    for meta, dist in zip(metas, dists):
        if dist <= DISTANCE_THRESHOLD:
            filtered_results.append({
                "time": meta.get("start_time", 0.0),
                "desc": meta.get("description", "bilinmeyen"),
                "dist": dist
            })

    if not filtered_results:
        print(f"  -> Sonuç bulundu ancak hiçbiri güvenilirlik eşiğini ({DISTANCE_THRESHOLD}) geçemedi.")
        continue

    # 2. Sonuçları amaca göre işle ve göster
    if intent == "count":
        # "kaç tane" sorgusu için, bulunan olayların geçtiği farklı saniyeleri say
        unique_timestamps = sorted(list(set(res["time"] for res in filtered_results)))
        count = len(unique_timestamps)
        print(f"\n[CEVAP] Sorgunuzla ilgili olay, yaklaşık {count} farklı saniyede tespit edildi.")
        if count > 0:
            zamanlar_str = ", ".join([f"{t:.1f}s" for t in unique_timestamps[:10]])
            print(f"  -> Görüldüğü anlar (ilk 10): {zamanlar_str}")

    elif intent == "when":
        # "ne zaman" sorgusu için, bulunan tüm zamanları listele
        unique_timestamps = sorted(list(set(res["time"] for res in filtered_results)))
        print(f"\n[CEVAP] Sorgunuzla ilgili olay şu zamanlarda görüldü:")
        for t in unique_timestamps:
            print(f"  -> {pretty_time(t)} ({t:.2f}s)")

    else:
        # Genel sorgular için en iyi sonucu detaylı göster
        print("\n[EN İYİ SONUÇ]")
        best_result = filtered_results[0]
        print(f"  Zaman: {pretty_time(best_result['time'])} ({best_result['time']:.2f}s)")
        print(f"  Benzerlik: {1 - best_result['dist']:.2f} (Uzaklık: {best_result['dist']:.3f})")
        print(f"  O an ekranda görülenler: '{best_result['desc']}'")

    print("-" * 20)

print("\nSorgulayıcı sonlandırıldı.")
