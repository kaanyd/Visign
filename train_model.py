import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Veriyi Yükle
print("Veri seti yükleniyor...")
data_dict = pickle.load(open('./data.pickle', 'rb'))

# Veri temizliği
data = []
labels = []
for i, d in enumerate(data_dict['data']):
    if len(d) == 42:
        data.append(d)
        labels.append(data_dict['labels'][i])

data = np.asarray(data)
labels = np.asarray(labels)

# 2. Eğitim/Test Bölme
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size=0.2, shuffle=True, stratify=labels)

# 3. Model Eğitimi
print("Model eğitiliyor...")

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    class_weight='balanced_subsample',
    random_state=42
)

model.fit(x_train, y_train)

# 4. Tahmin ve Değerlendirme
y_predict = model.predict(x_test)

score = accuracy_score(y_predict, y_test)
print(f'\nModel Başarısı: %{score * 100:.2f}')

print("\nAyrıntılı Sınıflandırma Raporu:")
print(classification_report(y_test, y_predict))

print("Karmaşıklık matrisi oluşturuluyor ve kaydediliyor...")

cm = confusion_matrix(y_test, y_predict)
plt.figure(figsize=(15, 12))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=np.unique(labels),
            yticklabels=np.unique(labels))

plt.title('Model Karmaşıklık Matrisi')
plt.xlabel('Tahmin Edilen')
plt.ylabel('Gerçek Değer')

plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Grafik 'confusion_matrix.png' olarak kaydedildi.")
plt.show()

# 5. Kayıt
f = open('model.p', 'wb')
pickle.dump({'model': model}, f)
f.close()
print("\nModel başarıyla 'model.p' olarak kaydedildi.")