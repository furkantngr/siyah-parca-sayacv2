"""
Siyah Parça Sayaç - Konfigürasyon Dosyası
==========================================
Tüm ayarlanabilir parametreler burada toplanmıştır.
Ortamınıza göre bu değerleri değiştirin.
"""

# ─────────────────────────────────────────────
# KAMERA AYARLARI
# ─────────────────────────────────────────────
# Kamera indeksi (0 = varsayılan kamera, 1 = ikinci kamera, vb.)
CAMERA_INDEX = 0

# Alternatif: Video dosyasından okumak için dosya yolunu girin
# Kamera yerine bir video dosyası kullanmak istiyorsanız bu satırı aktif edin:
# CAMERA_INDEX = "test_video.mp4"

# Kamera çözünürlüğü (piksel)
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# ─────────────────────────────────────────────
# PERFORMANS / FPS OPTİMİZASYONU
# ─────────────────────────────────────────────
# Frame atlama: Her N frame'de bir işleme yapılır (1 = tüm frame'ler)
# Yüksek değer = daha yüksek FPS ama daha az hassas sayım
FRAME_SKIP = 1

# İşleme ölçeği: Tespit için frame'i küçültme oranı (0.0 - 1.0)
# 1.0 = orijinal boyut, 0.5 = yarı boyut (4x daha az piksel = çok daha hızlı)
# Centroidler otomatik olarak orijinal boyuta geri ölçeklenir
PROCESS_SCALE = 1.0

# Thread'li kamera okuma: Kamera I/O'sunu arka plan thread'inde yapar
# Bu sayede ana thread sadece işlemeye odaklanır
THREADED_CAMERA = False

# FPS göstergesi: Ekranda anlık FPS değerini göster
SHOW_FPS = True

# ─────────────────────────────────────────────
# SİYAH RENK TESPİT AYARLARI
# ─────────────────────────────────────────────
# Tespit modu: "grayscale", "hsv" veya "combined"
#   grayscale — Klasik gri tonlama eşikleme (eski yöntem)
#   hsv       — HSV renk uzayı (aydınlatma değişimlerine dayanıklı)
#   combined  — HSV + adaptif eşiklemenin birleşimi (en güçlü)
DETECTION_MODE = "combined"

# Grayscale eşik değeri: Bu değerin altındaki pikseller "siyah" sayılır
# Değer aralığı: 0-255
# Düşük değer = sadece çok koyu nesneler, Yüksek değer = daha açık tonlar da dahil
BLACK_THRESHOLD = 60

# ─── HSV Renk Uzayı Ayarları ───
# Siyah nesneler için HSV aralığı:
#   H (Hue/Ton)       : 0-180  → Siyahta ton önemsiz, tüm aralık alınır
#   S (Saturation)     : 0-255  → Siyah düşük satürasyona sahiptir
#   V (Value/Parlaklık): 0-255  → Siyah = düşük V değeri
HSV_V_MAX = 80              # V kanalı üst sınır — bu değerin altı "siyah"
HSV_S_MAX = 255             # S kanalı üst sınır — genelde 255 bırakılır

# ─── Adaptif Eşikleme Ayarları ───
# Adaptif eşikleme, görüntünün farklı bölgelerine farklı eşik uygular
# Bu sayede eşit olmayan aydınlatmalarda bile iyi sonuç verir
ADAPTIVE_BLOCK_SIZE = 31    # Komşuluk boyutu (tek sayı, büyük = daha yumuşak)
ADAPTIVE_C = 10             # Hesaplanan eşikten çıkarılan sabit

# ─── Arka Plan Çıkarma (MOG2) Ayarları ───
# MOG2, arka planı öğrenerek sadece hareket eden nesneleri tespit eder.
# Sabit koyu yüzeyleri ve gölgeleri otomatik olarak eler.
# Bu filtre, seçili tespit moduyla birlikte çalışır (AND işlemi).
BG_SUBTRACTION_ENABLED = True       # True: MOG2 aktif, False: devre dışı
BG_MOG2_HISTORY = 500               # Arka plan modeli geçmişi (frame sayısı)
BG_MOG2_VAR_THRESHOLD = 50          # Varyans eşiği (düşük = daha duyarlı)
BG_MOG2_DETECT_SHADOWS = True       # Gölge tespiti (True = gölgeleri gri ile işaretle)
BG_MOG2_LEARNING_RATE = -1          # Öğrenme hızı (-1 = otomatik, 0-1 arası manuel)

# ─────────────────────────────────────────────
# NESNE FİLTRELEME AYARLARI
# ─────────────────────────────────────────────
# Minimum kontur alanı (piksel²)
# Bu değerden küçük nesneler gürültü olarak atlanır
MIN_CONTOUR_AREA = 3000

# Maksimum kontur alanı (piksel²) — çok büyük nesneleri (gölge vb.) elemek için
# 0 = sınır yok
MAX_CONTOUR_AREA = 0

# ─── Watershed Algoritması ───
# Watershed, bitişik/örtüşen nesneleri ayrı parçalara böler.
# Yoğun askılarda veya yan yana duran parçalarda kritik önem taşır.
WATERSHED_ENABLED = False           # True: Watershed aktif (bitişik parçalar için)
WATERSHED_DIST_THRESH = 0.3         # Mesafe eşiği oranı (0.0-1.0)
                                    # Düşük = daha fazla parçaya böler
                                    # Yüksek = sadece belirgin ayrımlar

# ─────────────────────────────────────────────
# GÖRÜNTÜ ÖN İŞLEME AYARLARI
# ─────────────────────────────────────────────
# Gaussian bulanıklaştırma çekirdek boyutu (tek sayı olmalı)
BLUR_KERNEL_SIZE = 11

# Morfolojik işlem çekirdek boyutu
MORPH_KERNEL_SIZE = 5

# ─────────────────────────────────────────────
# SAYIM MODU VE HATTI AYARLARI
# ─────────────────────────────────────────────
# Sayım modu: "line" veya "static"
#   line   — Nesne sayım hattını geçtiğinde sayılır (konveyör bandı)
#   static — Her frame'deki toplam nesne sayısı gösterilir (askı/raf sayımı)
COUNTING_MODE = "line"

# Sayım hattının ekrandaki konumu (0.0 - 1.0 arası oran)
# 0.5 = ekranın tam ortası
# Yatay hat için: üstten olan mesafe oranı
COUNT_LINE_POSITION = 0.5

# Sayım hattı yönü: "horizontal" veya "vertical"
COUNT_LINE_DIRECTION = "horizontal"

# Sayım hattı toleransı (piksel)
# Nesnenin hattı geçtiği kabul edilecek mesafe
COUNT_LINE_TOLERANCE = 30

# ─────────────────────────────────────────────
# ROI (İLGİ ALANI) AYARLARI
# ─────────────────────────────────────────────
# ROI, sadece belirli bir alanı işleyerek performansı artırır
# ve konveyör bandı dışındaki yanlış pozitif tespitleri önler.
# Koordinatlar 0.0-1.0 arası oransal değerlerdir (frame boyutuna göre).
ROI_ENABLED = False                 # True: ROI aktif, False: tüm frame işlenir
ROI_X = 0.1                         # Sol kenar oranı (0.0 = en sol)
ROI_Y = 0.1                         # Üst kenar oranı (0.0 = en üst)
ROI_W = 0.8                         # Genişlik oranı (1.0 = tam genişlik)
ROI_H = 0.8                         # Yükseklik oranı (1.0 = tam yükseklik)
COLOR_ROI = (255, 165, 0)           # Turuncu — ROI çerçeve rengi (BGR)

# ─────────────────────────────────────────────
# TAKİP AYARLARI
# ─────────────────────────────────────────────
# Bir nesne bu kadar frame boyunca görünmezse kayıttan düşer
MAX_DISAPPEARED_FRAMES = 40

# İki centroid arası maksimum mesafe (piksel)
# Bu mesafeden uzak centroidler farklı nesne sayılır
MAX_TRACKING_DISTANCE = 80

# ─── Kalman Filtresi Ayarları ───
# Kalman filtresi, nesne geçici olarak kaybolduğunda pozisyon tahmini yapar.
# Sabit hız modeli kullanır (x, y, vx, vy).
KALMAN_ENABLED = True               # True: Kalman filtreli takip
KALMAN_PROCESS_NOISE = 1e-2         # Süreç gürültüsü (düşük = daha yumuşak tahmin)
KALMAN_MEASUREMENT_NOISE = 1e-1     # Ölçüm gürültüsü (düşük = ölçüme daha çok güven)

# ─────────────────────────────────────────────
# GÖRSEL AYARLAR
# ─────────────────────────────────────────────
# Renk tanımları (BGR formatında)
COLOR_COUNT_LINE = (0, 255, 255)       # Sarı — sayım hattı
COLOR_COUNT_LINE_ACTIVE = (0, 255, 0)  # Yeşil — nesne geçerken
COLOR_CONTOUR = (0, 255, 0)            # Yeşil — kontur çizgisi
COLOR_CENTROID = (0, 0, 255)           # Kırmızı — centroid noktası
COLOR_TEXT = (255, 255, 255)            # Beyaz — yazılar
COLOR_TEXT_BG = (0, 0, 0)              # Siyah — yazı arka planı

# Pencere adı
WINDOW_NAME = "Siyah Parca Sayac"
