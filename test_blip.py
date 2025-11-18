import torch
from PIL import Image
import requests
from transformers import BlipProcessor, BlipForConditionalGeneration

# Modeli ve işlemciyi Hugging Face'den yükle
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-large")

# Mümkünse modeli GPU'ya taşı
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# İnternetten bir resim alalım
img_url = 'https://www.yesilodak.com/images/upload/MIMARLIK/yesil_odak_acik_plan_ofis_yerine_dinamik_esnek_ofis_tasarimi_4.jpg'
raw_image = Image.open(requests.get(img_url, stream=True).raw).convert('RGB')

# Resim için bir başlık (cümle) oluştur
inputs = processor(images=raw_image, return_tensors="pt").to(device)
out = model.generate(**inputs, max_new_tokens=50)
caption = processor.decode(out[0], skip_special_tokens=True)

# Oluşturulan cümleyi ekrana yazdır
print("Modelin Oluşturduğu Resim Yazısı:")
print(caption)