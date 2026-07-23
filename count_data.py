import pickle
import matplotlib.pyplot as plt
from collections import Counter

# 1. Veriyi Yükle
print("Veri seti okunuyor...")
try:
    data_dict = pickle.load(open('./data.pickle', 'rb'))
    labels = data_dict['labels']
except FileNotFoundError:
    print("HATA: data.pickle dosyası bulunamadı!")
    exit()

# 2. Sayım Yap
sayac = Counter(labels)
toplam_veri = len(labels)

print(f"\nTOPLAM VERİ SAYISI: {toplam_veri}")
print("-" * 30)
print(f"{'HARF':<10} | {'ADET':<10} | {'ORAN':<10}")
print("-" * 30)

# Harfleri alfabetik sıraya diz
sirali_harfler = sorted(sayac.items())

for harf, adet in sirali_harfler:
    oran = (adet / toplam_veri) * 100
    print(f"{harf:<10} | {adet:<10} | %{oran:.1f}")

print("-" * 30)

# 3. Grafik Çiz
harfler = [x[0] for x in sirali_harfler]
adetler = [x[1] for x in sirali_harfler]

plt.figure(figsize=(15, 8))
barlar = plt.bar(harfler, adetler, color='#3498db')

for bar in barlar:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 5, int(yval),
             ha='center', va='bottom', fontsize=9, rotation=0)

plt.xlabel('Sınıflar (Harfler)', fontsize=12)
plt.ylabel('Veri Sayısı', fontsize=12)
plt.title(f'Veri Seti Dağılımı (Toplam: {toplam_veri})', fontsize=14)
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Grafiği kaydet
plt.savefig('data_distribution.png', dpi=300, bbox_inches='tight')
print("\nGrafik 'data_distribution.png' olarak kaydedildi.")
plt.show()