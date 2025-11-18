import torch
from transformers import BlipProcessor, BlipForConditionalGeneration, AutoTokenizer, AutoModelForSeq2SeqLM
import cv2
import time
import warnings

warnings.filterwarnings("ignore")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"BLIP Model '{device}' üzerinde çalışacak şekilde ayarlandı.")

print("BLIP modeli yükleniyor...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
print("BLIP modeli başarıyla yüklendi.")


try:
    print("İngilizce'den Türkçe'ye çeviri modeli yükleniyor...")
    translation_model_name = "facebook/nllb-200-distilled-600M"
    tokenizer = AutoTokenizer.from_pretrained(translation_model_name)
    translator = AutoModelForSeq2SeqLM.from_pretrained(translation_model_name).to(device)
    print("Çeviri modeli başarıyla yüklendi.")
except Exception as e:
    print(f"Hata: Çeviri modeli yüklenirken bir sorun oluştu.\nHata: {e}")
    tokenizer = None
    translator = None


def translate_to_turkish(text):
    """NLLB modeli ile İngilizce'den Türkçe'ye çeviri yapar."""
    if tokenizer is None or translator is None:
        return text
    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True).to(device)
        translated_tokens = translator.generate(
            **inputs, forced_bos_token_id=tokenizer.lang_code_to_id["tur_Latn"]
        )
        translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
        return translated_text
    except Exception as e:
        print(f"Çeviri hatası: {e}")
        return text


# Kendi kamera bilgilerini buraya gir
rtsp_kullanici_adi = "admin"
rtsp_sifre = "Makro2024"
rtsp_adres = "192.168.1.64" # Ör: 192.168.1.50
rtsp_port = "554" # Genellikle 554'tür
rtsp_kanal_id = "1" # Genellikle 1'dir

# RTSP URL'sini formatla
rtsp_url = f"rtsp://{rtsp_kullanici_adi}:{rtsp_sifre}@{rtsp_adres}:{rtsp_port}/Streaming/Channels/{rtsp_kanal_id}/"

print(f"RTSP akışına bağlanılıyor: {rtsp_adres}")
cap = cv2.VideoCapture(rtsp_url)
if not cap.isOpened():
    print("Kamera açılamadı. Lütfen bağlı bir webcam olduğundan emin olun.")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
frame_interval = int(fps * 2) if fps > 0 else 60  
frame_count = 0

print("Webcam üzerinden canlı analiz başlatıldı...")
print("Çıkmak için 'q' tuşuna basın.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kare okunamadı, kamera bağlantısı kesildi.")
        break

    frame_count += 1

    if frame_count % frame_interval == 0:
        try:
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            inputs = processor(image, return_tensors="pt").to(device)

            out = model.generate(**inputs)
            eng_caption = processor.decode(out[0], skip_special_tokens=True)

            tr_caption = translate_to_turkish(eng_caption)

            print(f"\nİngilizce: {eng_caption}")
            print(f"Türkçe: {tr_caption}")

            cv2.putText(frame, tr_caption, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        except Exception as e:
            print(f"Analiz sırasında hata oluştu: {e}")

    cv2.imshow("BLIP - Canlı Görüntü Analizi", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Kamera kapatıldı, işlem sonlandırıldı.")
