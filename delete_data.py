import pickle
import os

PICKLE_FILE = 'data.pickle'
SILINECEK_SINIFLAR = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']

if not os.path.exists(PICKLE_FILE):
    print("HATA: data.pickle dosyası bulunamadı.")
    exit()

print(f">>> {PICKLE_FILE} yükleniyor...")
with open(PICKLE_FILE, 'rb') as f:
    data_dict = pickle.load(f)
    raw_data = data_dict['data']
    raw_labels = data_dict['labels']

print(f"İşlem Öncesi Toplam Veri: {len(raw_data)}")
print(f"Silinecek Hedef Sınıflar: {SILINECEK_SINIFLAR}")

# 2. AYIKLAMA İŞLEMİ
new_data = []
new_labels = []
deleted_count = 0

for d, l in zip(raw_data, raw_labels):
    label_str = str(l)

    if label_str in SILINECEK_SINIFLAR:
        deleted_count += 1
    else:
        new_data.append(d)
        new_labels.append(l)

# 3. KAYDET
if deleted_count > 0:
    print(f"\nTemizlik Raporu: Toplam {deleted_count} adet veri silindi.")
    print(f"Kalan Veri Sayısı: {len(new_data)}")

    with open(PICKLE_FILE, 'wb') as f:
        pickle.dump({'data': new_data, 'labels': new_labels}, f)
    print("BAŞARILI: Veri seti temizlendi ve kaydedildi.")
else:
    print("\nSilinecek sınıflara ait veri bulunamadı. Hiçbir şey silinmedi.")