import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import cv2
import requests
import sys # Hata ayıklama için sys eklendi

# 1. MODEL VE İŞLEMCİYİ YÜKLEME
# -----------------------------------------------------------------
print("BLIP modeli ve işlemcisi yükleniyor...")
try:
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")
except Exception as e:
    print(f"Hata: Model yüklenirken bir sorun oluştu. Hata: {e}")
    print("Lütfen internet bağlantınızı ve kütüphane kurulumlarınızı kontrol edin.")
    sys.exit() # Model yüklenemezse programı durdur

# Mümkünse modeli GPU'ya taşı
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Model '{device}' üzerinde çalışacak şekilde ayarlandı.")
# -----------------------------------------------------------------


# 2. VİDEO ANALİZ FONKSİYONU
# -----------------------------------------------------------------
def analyze_video(video_path, seconds_per_frame=2):
    """
    Verilen yoldaki videoyu analiz eder ve belirli aralıklarla karelerden metin açıklamaları üretir.
    """
    # Videoyu aç
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Hata: {video_path} video dosyası açılamadı.")
        print("Lütfen dosya yolunun doğru olduğundan ve dosyanın bozuk olmadığından emin olun.")
        return None # Hata durumunda None döndür

    # Videonun FPS (saniyedeki kare sayısı) değerini al
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    # Bazen FPS 0 dönebilir, bu durumda varsayılan bir değer atayalım
    if fps == 0:
        print("Uyarı: Videonun FPS değeri okunamadı. FPS=30 olarak varsayılacak.")
        fps = 30 
        
    frame_interval = fps * seconds_per_frame # Kaç karede bir işlem yapacağımızı belirle

    print(f"Video açıldı. FPS: {fps}, Her {frame_interval} karede bir analiz yapılacak.")

    frame_count = 0
    captions_list = []

    while cap.isOpened():
        # Bir sonraki kareyi oku
        ret, frame = cap.read()

        # ret = True ise kare başarıyla okundu demektir
        if not ret:
            break # Video bitti veya okuma hatası

        # Belirlediğimiz aralıkta bir kareyi işle
        if frame_count % frame_interval == 0:
            # OpenCV kareleri BGR formatında okur, PIL ve model RGB bekler. Dönüşüm yapmalıyız.
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_frame)

            # Zaman damgasını hesapla (saniye cinsinden)
            timestamp = frame_count / fps

            print(f"[{int(timestamp)} saniye] Analiz ediliyor...")

            # Resim için bir başlık (cümle) oluştur (İNGİLİZCE)
            inputs = processor(images=pil_image, return_tensors="pt").to(device)
            out = model.generate(**inputs, max_new_tokens=50)
            caption = processor.decode(out[0], skip_special_tokens=True)

            captions_list.append({"timestamp": timestamp, "caption": caption})
            print(f"  -> Çıktı (EN): {caption}")

        frame_count += 1

    # Video kaynağını serbest bırak
    cap.release()
    print("Video analizi tamamlandı.")
    return captions_list
# -----------------------------------------------------------------


# 3. KODU ÇALIŞTIRMA
# -----------------------------------------------------------------
# Dosya yolunu hatasız olması için doğrudan tam yol olarak yazıyoruz
video_file = r"C:\Staj2\VLM_Projem\test_video.mp4" 

# Fonksiyonu çağır
analysis_results = analyze_video(video_file, seconds_per_frame=2)

# Sonuçları göster
if analysis_results: # Sadece analysis_results boş değilse döngüye gir
    print("\n--- Analiz Sonuçları ---")
    for result in analysis_results:
        print(f"Zaman: {result['timestamp']:.2f}s - Açıklama: {result['caption']}")
else:
    print("Video analizi için hiçbir sonuç üretilemedi.")