# Proje: Görsel Hafıza (ChronoQuery)
# Dosya: indeksle.py (Versiyon 5.3 - HİBRİT MİMARİ - Threshold Tuning)
# MİMARİ: YOLO (Tespit) + CLIP (Filtreleme)
# GÜNCELLEME (v5.3): "Renkler nerede?" sorununu çözmek için:
# 1. 'TUR_THRESHOLD' (Tür Eşiği) %25'te (yüksek) tutuldu (Gürültüyü keser).
# 2. 'RENK_THRESHOLD' (Renk Eşiği) %20'ye (düşük) çekildi (Renkleri kurtarır).

import torch
from sentence_transformers import SentenceTransformer, util
from ultralytics import YOLO
import supervision as sv 
import chromadb
import cv2
import os
import time
import numpy as np
from PIL import Image

# ==================================================================
# 1. KATEGORİLERİ VE MODELLERİ YÜKLE
# ==================================================================
print("--- 'GÖRSEL HAFIZA' HİBRİT İNDEKSLEYİCİ BAŞLATILDI (v5.3 - Threshold Tuning) ---")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[1/5] Ana Cihaz (YOLO+CLIP) ayarlandı: {device}")

# v5.2 Filtre Listeleri
RENK_LISTESI = ["kırmızı", "beyaz", "siyah", "gri", "mavi", "sarı"]
TUR_LISTESI = [
    "polis arabası", "taksi", "kamyon", "tır", "otobüs", "minibüs", "motosiklet", 
    "yürüyen insan", "koşan insan", "bisikletli"
]
JOKER_LISTESI = ["araba", "insan"]
# -----------------------------

print(f"[2/5] Kategori listeleri (Renk: {len(RENK_LISTESI)}, Tür: {len(TUR_LISTESI)}) yüklendi.")

print("[3/5] YOLOv8 (nesne tespiti) modeli (cache'den) yükleniyor...")
yolo_model = YOLO('yolov8n.pt').to(device)
yolo_class_names = yolo_model.names

print("[4/5] CLIP modeli (detaylandırma) yükleniyor...")
clip_model = SentenceTransformer('clip-ViT-B-32', device=device)

print("[5/5] Çok dilli (kayıt/sorgu) modeli (cache'den) yükleniyor...")
query_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2', device='cpu')
print("      -> Sorgu modeli (CPU'da) başarıyla yüklendi.")

print("ChromaDB veritabanı başlatılıyor...")
db_path = "./chroma_db_storage"
client = chromadb.PersistentClient(path=db_path)
try:
    client.delete_collection(name="video_events")
    print("      -> Eski 'video_events' koleksiyonu temizlendi.")
except Exception as e:
    print("      -> Eski koleksiyon bulunamadı, yeni oluşturulacak.")
collection = client.create_collection(name="video_events")
print("      -> Yeni 'video_events' koleksiyonu oluşturuldu.")

print("CLIP Filtre listeleri vektöre çevriliyor...")
renk_vectors = clip_model.encode(RENK_LISTESI)
tur_vectors = clip_model.encode(TUR_LISTESI)
joker_vectors = clip_model.encode(JOKER_LISTESI)
print("Filtreler vektörleşti, analiz başlıyor.")


# ==================================================================
# 2. VİDEO ANALİZ VE İNDEKSLEME FONKSİYONU
# ==================================================================

event_id_counter = 0

def get_clip_confidence(image_vector, category_vectors):
    """Yardımcı fonksiyon: En yüksek benzerlik skorunu ve index'i döndürür"""
    similarities = util.cos_sim(image_vector, category_vectors)
    best_match_index = torch.argmax(similarities[0])
    best_score = similarities[0][best_match_index]
    return best_score.item(), best_match_index.item()

def get_detailed_description(crop_image, yolo_class_name):
    """
    v5.3 Motoru: Kırpılmış görüntüyü ve YOLO sınıfını alır,
    CLIP filtrelerini kullanarak detaylı bir cümle döndürür.
    """
    try:
        image_vector = clip_model.encode(Image.fromarray(crop_image))
        
        renk_score, renk_index = get_clip_confidence(image_vector, renk_vectors)
        tur_score, tur_index = get_clip_confidence(image_vector, tur_vectors)
        
        # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        # GÜNCELLEME (v5.3): Eşikleri ayırdık (Tuning)
        RENK_THRESHOLD = 0.19 # Renkleri yakalamak için daha da GEVŞEK
        TUR_THRESHOLD = 0.24  # Türleri (polis arabası) yakalamak için biraz daha GEVŞEK
        # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        
        bulunan_renk = RENK_LISTESI[renk_index] if renk_score > RENK_THRESHOLD else None
        bulunan_tur = TUR_LISTESI[tur_index] if tur_score > TUR_THRESHOLD else None

        # 1. Hem Renk hem Tür bulundu (En iyi senaryo)
        if bulunan_renk and bulunan_tur:
            # "beyaz" (%21) ve "polis arabası" (%26) bulundu -> "beyaz polis arabası"
            return f"{bulunan_renk} {bulunan_tur}"
            
        # 2. Sadece Tür bulundu
        if bulunan_tur:
            # "polis arabası" (%26) bulundu -> "polis arabası"
            return bulunan_tur
            
        # 3. Sadece Renk bulundu
        if bulunan_renk:
            # "beyaz" (%21) bulundu -> "beyaz araba" (YOLO sınıfıyla birleştir)
            return f"{bulunan_renk} {yolo_class_name}"
            
        # 4. Hiçbir şey bulunamadı (Aşırı Filtrelemeyi Önle!)
        # YOLO'nun temel sınıfını joker olarak kullan. Bu, "kırmızı" gibi renkleri
        # veya "polis arabası" gibi türleri yakalayamadığımızda bile olayın kaybolmasını engeller.
        return yolo_class_name # "car", "person", "truck" vb.

    except Exception as e:
        print(f"CLIP hatası: {e}")
        return None 

def save_event_to_db(description, start_time, end_time):
    global event_id_counter
    # v5.4: Artık tek bir açıklama yerine, bir zaman damgasındaki tüm açıklamaları listeliyoruz.
    # Açıklamaları sorgu için birleştiriyoruz ama meta veride ayrı tutuyoruz.
    full_description = ", ".join(description)
    print(f"      -> HAFIZA KAYDI (ID {event_id_counter}): {start_time:.2f}s anında görülenler: {full_description}")
    embedding = query_model.encode(full_description).tolist()
    collection.add(
        embeddings=[embedding],
        metadatas=[{
            "description": full_description, # Sorgu için birleşik metin
            "start_time": start_time,
            "end_time": end_time
        }],
        ids=[f"event_{event_id_counter}"]
    )
    event_id_counter += 1

def index_video(video_path, seconds_per_analysis=1.0):
    print(f"\n--- Video Analizi Başlatıldı (HİBRİT MOD v5.3) ---")
    print(f"Dosya: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"HATA: {video_path} dosyası açılamadı!")
        return
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps > 60:
        fps = 30 
    print(f"Video FPS'i: {fps} olarak ayarlandı.")

    last_analyzed_time = -1
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        current_time_seconds = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        
        if current_time_seconds - last_analyzed_time < seconds_per_analysis:
            continue
        last_analyzed_time = current_time_seconds

        results = yolo_model(frame, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)
        
        # İYİLEŞTİRME: YOLO filtresini daha dinamik hale getirelim.
        # Sadece 'car', 'person' değil, 'bicycle', 'bus', 'truck' gibi
        # TUR_LISTESI'nde geçen tüm potansiyel sınıfları dahil edelim.
        detections = detections[
            (detections.class_id == 0) | # person
            (detections.class_id == 1) | # bicycle
            (detections.class_id == 2) | # car
            (detections.class_id == 3) | # motorcycle
            (detections.class_id == 5) | # bus
            (detections.class_id == 7)   # truck
        ]

        
        current_frame_descriptions = set()

        # v5.1'deki sağlam döngü
        for bbox, class_id in zip(
            detections.xyxy,
            detections.class_id
        ):
            
            yolo_class_name = yolo_class_names[int(class_id)]
            
            crop_bgr = sv.crop_image(image=frame, xyxy=bbox)
            if crop_bgr.size == 0:
                continue 
            
            crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
            
            description = get_detailed_description(crop_rgb, yolo_class_name)
            
            if description is not None:
                current_frame_descriptions.add(description)
        
        # --- YENİ HAFIZA MANTIĞI (v5.4) ---
        # Karmaşık olay takibi yerine, her analiz anını doğrudan kaydet.
        if current_frame_descriptions:
            # Set'i listeye çevir
            descriptions_list = list(current_frame_descriptions)
            save_event_to_db(
                descriptions_list,
                current_time_seconds,
                current_time_seconds # Başlangıç ve bitiş aynı
            )
        
    # --- Döngü Bitti ---
    print(f"[{current_time_seconds:.2f}s] Video Bitti. Analiz tamamlandı.")
    cap.release()
    print(f"\n--- İndeksleme Tamamlandı ---")
    print_db_summary()

# ==================================================================
# 3. VERİTABANI ÖZETİ
# ==================================================================

def print_db_summary():
    print("\n--- 'Hafıza' (ChromaDB) Özeti ---")
    count = collection.count()
    if count == 0:
        print("Veritabanına hiçbir olay kaydedilmedi.")
        return
    print(f"Veritabanında toplam {count} adet olay (event) mevcut.")
    events = collection.get(limit=20, include=["metadatas"])
    print("\nKaydedilen olaylar:")
    for meta in events['metadatas']:
        desc = meta['description']
        start = meta['start_time']
        end = meta['end_time']
        print(f"  -> '{desc}' (Başlangıç: {start:.2f}s, Bitiş: {end:.2f}s)")

# ==================================================================
# 4. SCRIPT'İ ÇALIŞTIR
# ==================================================================

video_file_path = r"C:\Staj2\VLM_Projem\trafik.mp4" 
index_video(video_file_path, seconds_per_analysis=1.0)