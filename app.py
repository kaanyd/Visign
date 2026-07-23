import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import sys
import cv2
import pickle
import numpy as np
import mediapipe as mp
from collections import deque, Counter
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
import pyttsx3
import ctypes

#Sabitler ve Ayarlar
CONFIDENCE_THRESHOLD = 0.75
STABILITY_FRAMES = 8
ICON_NAME = "visign_icon.ico"

SUGGESTIONS_TR = [
    "merhaba", "hosgeldiniz", "hocam", "esenlikler", "nasilsiniz", "iyiyim", "tesekkur", "ederim", "rica", "lutfen", "evet",
    "hayir", "tamam", "proje", "sunum", "atilla", "kaan", "mert", "kastamonu", "universitesi",
    "muhendislik", "fakultesi", "bilgisayar", "muhendisligi", "yapay", "zeka", "uzman", "sistemler", "isaret", "dili",
    "tanima", "anla", "anladim", "ankara", "anne", "ara", "araba", "asla", "asker", "bak", "baba", "bilgi", "biliyorum",
    "bursa", "derece", "ders", "doktor", "dogru", "final", "hata", "iyi", "istanbul", "kalem", "kale", "kamera", "kapi",
    "kardes", "kod", "kodlama", "konya", "masa", "mavi", "merkez", "neden", "nasil", "okul", "oku", "ogrenci", "olay", "polis",
    "program", "programlama", "renk", "resim", "robot", "rol", "samsun", "sari", "saygi", "sayi", "sevgi", "sinav", "sinif",
    "tarih", "teknoloji", "tekne", "veri", "yaz", "yazilim"
]

SUGGESTIONS_EN = [
    "visign", "hello", "world", "welcome", "project", "presentation", "computer", "engineering", "artificial", "intelligence",
    "vision", "software", "code", "camera", "school", "exam", "thanks", "please", "help", "understand", "art", "brother",
    "call", "car", "cat", "cold", "come", "do", "doctor", "end", "exit", "far", "father", "go", "good", "in", "moon", "more",
    "morning", "mother", "no", "now", "okay", "old", "pen", "pencil", "play", "point", "police", "press", "program", "robot",
    "science", "sister", "so", "soft", "soldier", "table", "take", "that", "use", "visit", "well", "year", "yes"
]

class AudioWorker(QThread):
    def __init__(self, text, lang_mode):
        super().__init__()
        self.text = text
        self.lang_mode = lang_mode

    def run(self):
        try:
            engine = pyttsx3.init()
            voices = engine.getProperty('voices')
            target_voice_id = None

            for voice in voices:
                v_name = voice.name.lower()
                v_id = voice.id.lower()
                if self.lang_mode == 'TR':
                    if 'turkish' in v_name or 'tr_tr' in v_id or 'tolga' in v_name or 'hemera' in v_name:
                        target_voice_id = voice.id
                        break
                else:
                    if 'english' in v_name or 'en_us' in v_id or 'david' in v_name or 'zira' in v_name:
                        target_voice_id = voice.id
                        break

            if target_voice_id:
                engine.setProperty('voice', target_voice_id)

            engine.setProperty('rate', 125) #Ses hız ayarı
            engine.say(self.text)
            engine.runAndWait()
        except Exception as e:
            print(f"Ses Hatası: {e}")

#Ana Uygulama
class VisignApp(QMainWindow):
    def __init__(self):
        super().__init__()

        #Model Yükleme
        self.model = None
        try:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(base_dir, 'model.p')
            if os.path.exists(model_path):
                model_dict = pickle.load(open(model_path, 'rb'))
                self.model = model_dict['model']
            else:
                print("UYARI: model.p dosyası bulunamadı!")
        except Exception as e:
            print(f"UYARI: Model yüklenirken hata oluştu: {e}")

        #MediaPipe Ayarları
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.hands = self.mp_hands.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.6)

        self.current_sentence = ""
        self.prediction_history = deque(maxlen=STABILITY_FRAMES)
        self.last_added_char = ""
        self.current_threshold = 0.75
        self.is_left_handed = False

        self.is_detection_active = False
        self.is_turkish_mode = True
        self.active_dictionary = SUGGESTIONS_TR

        self.initUI()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)

        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                print("UYARI: Kamera açılamadı.")
        except:
            print("Kamera Hatası")

        self.timer.start(30)

    def initUI(self):
        self.setWindowTitle("Visign")
        self.setGeometry(100, 100, 1280, 760)
        self.setStyleSheet("QMainWindow {background-color: #2c3e50;}")

        if os.path.exists(ICON_NAME):
            self.setWindowIcon(QIcon(ICON_NAME))

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout()
        main_widget.setLayout(main_layout)

        #Sol
        video_container = QVBoxLayout()
        video_container.addStretch()

        self.image_label = QLabel(self)
        self.image_label.setFixedSize(800, 600)
        self.image_label.setStyleSheet("border: 4px solid #ecf0f1; background-color: black; border-radius: 10px;")
        video_container.addWidget(self.image_label, alignment=Qt.AlignCenter)

        self.lbl_system_info = QLabel("Sistem Hazır - Başlamak için Butona Basın", self)
        font_info = QFont('Segoe UI', 14)
        font_info.setItalic(True)
        self.lbl_system_info.setFont(font_info)
        self.lbl_system_info.setStyleSheet("color: #f1c40f; margin-top: 10px;")
        self.lbl_system_info.setAlignment(Qt.AlignCenter)
        video_container.addWidget(self.lbl_system_info, alignment=Qt.AlignCenter)

        video_container.addStretch()
        main_layout.addLayout(video_container)

        #Sağ
        controls_container = QVBoxLayout()
        controls_container.setContentsMargins(20, 20, 20, 20)

        #1. Analiz Kutusu
        self.lbl_prediction_box = QLabel("...")
        self.lbl_prediction_box.setFixedSize(120, 120)
        self.lbl_prediction_box.setFont(QFont('Segoe UI', 60, QFont.Bold))
        self.lbl_prediction_box.setAlignment(Qt.AlignCenter)
        self.lbl_prediction_box.setStyleSheet("""
            QLabel { background-color: #34495e; color: #95a5a6; border: 3px dashed #95a5a6; border-radius: 15px; }
        """)
        controls_container.addWidget(self.lbl_prediction_box, alignment=Qt.AlignCenter)

        controls_container.addSpacing(10)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFixedHeight(20)
        self.progress_bar.setStyleSheet("""
            QProgressBar { border: 2px solid #bdc3c7; border-radius: 5px; text-align: center; color: white; background-color: #34495e; }
            QProgressBar::chunk { background-color: #e67e22; border-radius: 3px; }
        """)
        controls_container.addWidget(self.progress_bar)

        controls_container.addSpacing(20)

        # 2. Yazı Çıktısı
        lbl_res_title = QLabel("📝 Yazı Çıktısı")
        lbl_res_title.setFont(QFont('Segoe UI', 16, QFont.Bold))
        lbl_res_title.setStyleSheet("color: white;")
        controls_container.addWidget(lbl_res_title)

        self.text_display = QTextEdit()
        self.text_display.setFont(QFont('Segoe UI', 20))
        self.text_display.setReadOnly(True)
        self.text_display.setStyleSheet("""
            QTextEdit { background-color: #ecf0f1; color: #2c3e50; border-radius: 10px; padding: 10px; }
        """)

        self.text_display.installEventFilter(self)

        controls_container.addWidget(self.text_display)

        controls_container.addSpacing(10)

        #Çoklu Öneri
        self.suggestion_container = QWidget()
        self.suggestion_layout = QHBoxLayout(self.suggestion_container)
        self.suggestion_layout.setContentsMargins(0, 0, 0, 0)
        self.suggestion_layout.setSpacing(10)
        controls_container.addWidget(self.suggestion_container)
        self.suggestion_container.hide()

        controls_container.addSpacing(15)

        #3. Ayarlar
        settings_group = QGroupBox("⚙️ Ayarlar")
        settings_group.setFont(QFont('Segoe UI', 12, QFont.Bold))
        settings_group.setStyleSheet("""
            QGroupBox { color: #ecf0f1; border: 2px solid #34495e; border-radius: 10px; margin-top: 10px; padding-top: 20px; background-color: #34495e; }
            QGroupBox::title { subcontrol-origin: margin; left: 15px; padding: 0 5px; color: #bdc3c7; }
        """)
        settings_layout = QVBoxLayout()
        settings_group.setLayout(settings_layout)

        self.btn_lang_toggle = QPushButton("Türkçe")
        self.btn_lang_toggle.setFont(QFont('Segoe UI', 10, QFont.Bold))
        self.btn_lang_toggle.setCheckable(True)
        self.btn_lang_toggle.setFocusPolicy(Qt.NoFocus)
        self.btn_lang_toggle.setCursor(Qt.PointingHandCursor)
        self.btn_lang_toggle.setStyleSheet("""
            QPushButton { background-color: #27ae60; color: white; border-radius: 8px; padding: 10px; border: 2px solid #2ecc71; }
            QPushButton:checked { background-color: #2980b9; border: 2px solid #3498db; }
        """)
        self.btn_lang_toggle.toggled.connect(self.toggle_language)
        settings_layout.addWidget(self.btn_lang_toggle)

        settings_layout.addSpacing(5)

        self.btn_hand_toggle = QPushButton("Sağ El")
        self.btn_hand_toggle.setFont(QFont('Segoe UI', 10, QFont.Bold))
        self.btn_hand_toggle.setCheckable(True)
        self.btn_hand_toggle.setFocusPolicy(Qt.NoFocus)
        self.btn_hand_toggle.setCursor(Qt.PointingHandCursor)
        self.btn_hand_toggle.setStyleSheet("""
            QPushButton { background-color: #7f8c8d; color: white; border-radius: 8px; padding: 10px; border: 2px solid #95a5a6; }
            QPushButton:checked { background-color: #d35400; border: 2px solid #e67e22; }
        """)
        self.btn_hand_toggle.toggled.connect(self.toggle_left_hand)
        settings_layout.addWidget(self.btn_hand_toggle)

        settings_layout.addSpacing(10)

        self.lbl_threshold_val = QLabel(f"🛡️ Güven Eşiği: %{int(self.current_threshold * 100)}")
        self.lbl_threshold_val.setFont(QFont('Segoe UI', 10))
        self.lbl_threshold_val.setStyleSheet("color: #ecf0f1; background: transparent;")
        settings_layout.addWidget(self.lbl_threshold_val)

        self.slider_threshold = QSlider(Qt.Horizontal)
        self.slider_threshold.setRange(0, 100)
        self.slider_threshold.setValue(int(self.current_threshold * 100))
        self.slider_threshold.setFocusPolicy(Qt.NoFocus)
        self.slider_threshold.setStyleSheet("""
            QSlider::groove:horizontal { height: 6px; background: #2c3e50; border-radius: 3px; }
            QSlider::handle:horizontal { background: #1abc9c; width: 16px; margin: -5px 0; border-radius: 8px; }
        """)
        self.slider_threshold.valueChanged.connect(self.update_threshold_val)
        settings_layout.addWidget(self.slider_threshold)

        controls_container.addWidget(settings_group)
        controls_container.addSpacing(20)

        #4. Butonlar
        self.btn_toggle_detection = QPushButton("Başlat")
        self.btn_toggle_detection.setFont(QFont('Segoe UI', 11, QFont.Bold))
        self.btn_toggle_detection.setCursor(Qt.PointingHandCursor)
        self.btn_toggle_detection.setFocusPolicy(Qt.NoFocus)
        self.btn_toggle_detection.setStyleSheet("""
            QPushButton { background-color: #27ae60; color: white; border: none; border-radius: 8px; padding: 12px; }
            QPushButton:hover { background-color: #2ecc71; border: 2px solid white; }
        """)
        self.btn_toggle_detection.clicked.connect(self.toggle_detection_state)
        controls_container.addWidget(self.btn_toggle_detection)

        controls_container.addSpacing(10)

        grid_layout = QGridLayout()
        btn_speak = self.create_modern_btn("🔊 SESLENDİR", "#3498db", self.speak_text)
        btn_space = self.create_modern_btn("BOŞLUK", "#95a5a6", self.add_space)
        btn_backspace = self.create_modern_btn("⌫ SİL", "#e67e22", self.backspace)
        btn_clear = self.create_modern_btn("🗑️ TEMİZLE", "#c0392b", self.clear_all)

        grid_layout.addWidget(btn_speak, 0, 0, 1, 2)
        grid_layout.addWidget(btn_space, 1, 0, 1, 2)
        grid_layout.addWidget(btn_backspace, 2, 0)
        grid_layout.addWidget(btn_clear, 2, 1)

        controls_container.addLayout(grid_layout)
        controls_container.addStretch()
        main_layout.addLayout(controls_container)

    def create_modern_btn(self, text, color, func):
        btn = QPushButton(text)
        btn.setFont(QFont('Segoe UI', 11, QFont.Bold))
        btn.setFocusPolicy(Qt.NoFocus)
        btn.setStyleSheet(f"""
            QPushButton {{ background-color: {color}; color: white; border: none; border-radius: 8px; padding: 12px; }}
            QPushButton:hover {{ background-color: white; color: {color}; border: 2px solid {color}; }}
            QPushButton:pressed {{ background-color: {color}; color: white; }}
        """)
        btn.clicked.connect(func)
        return btn

    def toggle_detection_state(self):
        self.is_detection_active = not self.is_detection_active
        if self.is_detection_active:
            self.prediction_history.clear()
            self.last_added_char = ""

            self.btn_toggle_detection.setText("Duraklat")
            self.btn_toggle_detection.setStyleSheet("""
                QPushButton { background-color: #c0392b; color: white; border: none; border-radius: 8px; padding: 12px; }
                QPushButton:hover { background-color: #e74c3c; border: 2px solid white; }
            """)
            self.lbl_prediction_box.setText("?")
            self.lbl_prediction_box.setStyleSheet("""
                QLabel { background-color: #2c3e50; color: #2ecc71; border: 3px solid #2ecc71; border-radius: 15px; }
            """)
        else:
            self.btn_toggle_detection.setText("Başlat")
            self.btn_toggle_detection.setStyleSheet("""
                QPushButton { background-color: #27ae60; color: white; border: none; border-radius: 8px; padding: 12px; }
                QPushButton:hover { background-color: #2ecc71; border: 2px solid white; }
            """)
            self.lbl_system_info.setText("Sistem Duraklatıldı")
            self.lbl_system_info.setStyleSheet("color: #f1c40f; margin-top: 10px;")
            self.lbl_prediction_box.setText("...")
            self.lbl_prediction_box.setStyleSheet("""
                QLabel { background-color: #34495e; color: #95a5a6; border: 3px dashed #95a5a6; border-radius: 15px; }
            """)
            self.progress_bar.setValue(0)

    def update_threshold_val(self):
        val = self.slider_threshold.value()
        self.current_threshold = val / 100.0
        self.lbl_threshold_val.setText(f"🛡️ Güven Eşiği: %{val}")

    def toggle_left_hand(self, checked):
        self.is_left_handed = checked
        if self.is_left_handed:
            self.btn_hand_toggle.setText("Sol El")
        else:
            self.btn_hand_toggle.setText("Sağ El")
        mode_text = "SOL EL" if self.is_left_handed else "SAĞ EL"
        self.lbl_system_info.setText(f"Mod Değişti: {mode_text}")

    def toggle_language(self, checked):
        if checked:
            self.is_turkish_mode = False
            self.active_dictionary = SUGGESTIONS_EN
            self.lbl_system_info.setText("Sistem Hazır - Seslendir: İngilizce")
            self.btn_lang_toggle.setText("İngilizce")
        else:
            self.is_turkish_mode = True
            self.active_dictionary = SUGGESTIONS_TR
            self.lbl_system_info.setText("Sistem Hazır - Seslendir: Türkçe")
            self.btn_lang_toggle.setText("Türkçe")
        self.suggestion_container.hide()

    def eventFilter(self, source, event):
        if event.type() == QEvent.KeyPress and source is self.text_display:
            if event.key() == Qt.Key_Space:
                self.add_space()
                return True
            elif event.key() == Qt.Key_Backspace:
                self.backspace()
                return True
        return super().eventFilter(source, event)

    #Klavye Kısayolları
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Space:
            self.add_space()
        elif event.key() == Qt.Key_Backspace:
            self.backspace()
        else:
            super().keyPressEvent(event)

    def update_frame(self):
        try:
            ret, frame = self.cap.read()
            if not ret: return

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(frame_rgb)

            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                                               self.mp_drawing_styles.get_default_hand_landmarks_style(),
                                               self.mp_drawing_styles.get_default_hand_connections_style())

                if not self.is_detection_active:
                    display_frame = cv2.flip(frame, 1)
                    display_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                    h, w, ch = display_rgb.shape
                    bytes_per_line = ch * w
                    convert_to_Qt_format = QImage(display_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
                    self.image_label.setPixmap(
                        QPixmap.fromImage(convert_to_Qt_format).scaled(800, 600, Qt.KeepAspectRatio))
                    return

                data_aux = []
                x_ = []
                y_ = []
                current_char_pred = None
                max_proba = 0.0

                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    if self.is_left_handed: x = 1.0 - x
                    x_.append(x)
                    y_.append(y)
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    if self.is_left_handed: x = 1.0 - x
                    data_aux.append(x - min(x_))
                    data_aux.append(y - min(y_))

                if self.model:
                    try:
                        prediction = self.model.predict([np.asarray(data_aux)])
                        proba = self.model.predict_proba([np.asarray(data_aux)])
                        max_proba = np.max(proba)
                        confidence_val = int(max_proba * 100)

                        if max_proba > self.current_threshold:
                            current_char_pred = str(prediction[0])
                            self.lbl_prediction_box.setText(current_char_pred.upper())
                            self.lbl_prediction_box.setStyleSheet(
                                "QLabel { background-color: #2c3e50; color: #2ecc71; border: 3px solid #2ecc71; border-radius: 15px; }")
                            self.lbl_system_info.setText(f"Algılandı: {current_char_pred.upper()} (%{confidence_val})")
                            self.lbl_system_info.setStyleSheet("color: #2ecc71; margin-top: 10px;")
                            self.progress_bar.setStyleSheet(
                                "QProgressBar { border: 2px solid #bdc3c7; background-color: #34495e; border-radius: 5px; text-align: center; color: white; } QProgressBar::chunk { background-color: #2ecc71; border-radius: 3px; }")
                        else:
                            self.lbl_prediction_box.setText("?")
                            self.lbl_prediction_box.setStyleSheet(
                                "QLabel { background-color: #2c3e50; color: #f39c12; border: 3px dashed #f39c12; border-radius: 15px; }")
                            self.lbl_system_info.setText(f"Analiz... (%{confidence_val})")
                            self.lbl_system_info.setStyleSheet("color: #f39c12; margin-top: 10px;")
                            self.progress_bar.setStyleSheet(
                                "QProgressBar { border: 2px solid #bdc3c7; background-color: #34495e; border-radius: 5px; text-align: center; color: white; } QProgressBar::chunk { background-color: #f39c12; border-radius: 3px; }")
                    except:
                        pass

                self.progress_bar.setValue(int(max_proba * 100))

                #Kararlılık Mekanizması

                if current_char_pred:
                    self.prediction_history.append(current_char_pred)
                else:
                    self.prediction_history.append("None")

                if len(self.prediction_history) == STABILITY_FRAMES:
                    most_common, count = Counter(self.prediction_history).most_common(1)[0]
                    if most_common != "None" and count > (STABILITY_FRAMES * 0.8):
                        if most_common != self.last_added_char:
                            self.current_sentence += most_common
                            self.text_display.setText(self.current_sentence)
                            self.text_display.verticalScrollBar().setValue(
                                self.text_display.verticalScrollBar().maximum())
                            self.last_added_char = most_common
                            self.prediction_history.clear()
                            self.check_autocomplete()
                    if most_common == "None": self.last_added_char = ""

            else:
                if self.is_detection_active:
                    self.lbl_prediction_box.setText("...")
                    self.lbl_prediction_box.setStyleSheet(
                        "QLabel { background-color: #2c3e50; color: #7f8c8d; border: 3px dashed #7f8c8d; border-radius: 15px; }")
                    self.lbl_system_info.setText("Kamera Görüş Alanında El Bekleniyor...")
                    self.lbl_system_info.setStyleSheet("color: #7f8c8d; margin-top: 10px;")
                    self.progress_bar.setValue(0)

            display_frame = cv2.flip(frame, 1)
            display_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            h, w, ch = display_rgb.shape
            bytes_per_line = ch * w
            convert_to_Qt_format = QImage(display_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.image_label.setPixmap(QPixmap.fromImage(convert_to_Qt_format).scaled(800, 600, Qt.KeepAspectRatio))
        except Exception as e:
            pass

    def check_autocomplete(self):
        if not self.current_sentence:
            self.suggestion_container.hide()
            return

        words = self.current_sentence.strip().split(" ")
        last_fragment = words[-1]

        if len(last_fragment) < 1:
            self.suggestion_container.hide()
            return

        matches = []
        for word in self.active_dictionary:
            if word.startswith(last_fragment.lower()) and word != last_fragment.lower():
                matches.append(word)
                if len(matches) >= 3:
                    break

        if matches:
            for i in reversed(range(self.suggestion_layout.count())):
                self.suggestion_layout.itemAt(i).widget().setParent(None)

            for match in matches:
                btn = QPushButton(match)
                btn.setFont(QFont('Segoe UI', 11, QFont.Bold))
                btn.setFocusPolicy(Qt.NoFocus)
                btn.setCursor(Qt.PointingHandCursor)
                btn.setStyleSheet("""
                    QPushButton { background-color: #f1c40f; color: #2c3e50; border-radius: 8px; padding: 10px; }
                    QPushButton:hover { background-color: #f39c12; }
                """)
                btn.clicked.connect(lambda checked, w=match: self.accept_suggestion(w))
                self.suggestion_layout.addWidget(btn)

            self.suggestion_container.show()
        else:
            self.suggestion_container.hide()

    def accept_suggestion(self, suggestion):
        words = self.current_sentence.strip().split(" ")
        words[-1] = suggestion
        self.current_sentence = " ".join(words) + " "
        self.text_display.setText(self.current_sentence)
        self.suggestion_container.hide()
        self.last_added_char = ""

    def backspace(self):
        self.current_sentence = self.current_sentence[:-1]
        self.text_display.setText(self.current_sentence)
        self.last_added_char = ""
        self.check_autocomplete()

    def add_space(self):
        self.current_sentence += " ";
        self.text_display.setText(self.current_sentence);
        self.suggestion_container.hide();
        self.last_added_char = ""

    def clear_all(self):
        self.current_sentence = "";
        self.text_display.setText("");
        self.suggestion_container.hide();
        self.last_added_char = ""

    def speak_text(self):
        text = self.current_sentence.strip()
        lang_code = 'TR' if self.is_turkish_mode else 'EN'
        if text:
            self.worker = AudioWorker(text, lang_code)
            self.worker.start()

    def closeEvent(self, event):
        self.cap.release();
        event.accept()


if __name__ == '__main__':
    myappid = 'visign.proje'
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(myappid)
    except:
        pass

    app = QApplication(sys.argv)

    if os.path.exists(ICON_NAME):
        app.setWindowIcon(QIcon(ICON_NAME))

    ex = VisignApp()
    ex.show()
    sys.exit(app.exec_())