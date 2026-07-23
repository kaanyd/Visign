import os
import cv2
import time

DATA_DIR = './raw_data_new'
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

target_classes = ['m', 'n', 't']

dataset_size = 200

cap = cv2.VideoCapture(0)

for j in target_classes:
    class_path = os.path.join(DATA_DIR, j)
    if not os.path.exists(class_path):
        os.makedirs(class_path)

    print(f'SINIF: {j} için veri toplanıyor. Hazır olun!')

    # 1. Bekleme Ekranı (Q'ya basana kadar bekle)
    while True:
        ret, frame = cap.read()
        if not ret: continue

        cv2.putText(frame, f'Harf: {j}', (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, 'Hazirsaniz "Q" basin', (50, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.imshow('Veri Toplama', frame)
        if cv2.waitKey(25) == ord('q'):
            break

    # 2. Kayıt Aşaması
    counter = 0
    while counter < dataset_size:
        ret, frame = cap.read()
        if not ret: continue

        cv2.imshow('Veri Toplama', frame)
        cv2.waitKey(25)

        unique_name = f'benim_verim_{int(time.time())}_{counter}.jpg'
        cv2.imwrite(os.path.join(class_path, unique_name), frame)

        counter += 1

    print(f'{j} tamamlandı.')

cap.release()
cv2.destroyAllWindows()