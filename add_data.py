import os
import pickle
import mediapipe as mp
import cv2

PICKLE_FILE = 'data.pickle'
NEW_DATA_DIR = './raw_data_new'

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

if not os.path.exists(PICKLE_FILE):
    print("HATA: data.pickle bulunamadı! Önce ana veriyi oluşturmalısınız.")
    exit()

print(f">>> {PICKLE_FILE} yükleniyor...")
with open(PICKLE_FILE, 'rb') as f:
    data_dict = pickle.load(f)
    data = data_dict['data']
    labels = data_dict['labels']

print(f"Mevcut Veri Sayısı: {len(data)}")
print("Veri güncelleme işlemi başlatıldı.")

if not os.path.exists(NEW_DATA_DIR):
    print(f"\nUYARI: '{NEW_DATA_DIR}' klasörü bulunamadı! Yeni veri eklenmiyor.")
else:
    print(f"\n>>> '{NEW_DATA_DIR}' klasöründeki yeni veriler işleniyor...")
    added_count = 0

    for dir_ in os.listdir(NEW_DATA_DIR):
        class_path = os.path.join(NEW_DATA_DIR, dir_)
        if not os.path.isdir(class_path):
            continue

        print(f"   -> {dir_} sınıfı işleniyor...")

        for img_path in os.listdir(class_path):
            full_path = os.path.join(class_path, img_path)

            img = cv2.imread(full_path)
            if img is None: continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            results = hands.process(img_rgb)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                data_aux = []
                x_ = []
                y_ = []

                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    x_.append(x)
                    y_.append(y)

                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x - min(x_))
                    data_aux.append(y - min(y_))

                data.append(data_aux)
                labels.append(dir_)  # Klasör adı neyse (U, V) etiket o olur.
                added_count += 1

    print(f"Ekleme Raporu: Toplam {added_count} yeni veri eklendi.")

print(f"\nSon Durum: Toplam {len(data)} veri kaydediliyor...")

with open(PICKLE_FILE, 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print("İşlem tamamlandı. data.pickle güncellendi.")