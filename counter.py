"""
Siyah Parça Sayaç — Ana Uygulama
==================================
Tepegöz kamera ile üretim hattından geçen siyah parçaları sayar.

Kullanım:
    python counter.py

Kısayollar:
    q — Çıkış
    r — Sayacı sıfırla
    + — Eşik değerini artır
    - — Eşik değerini azalt
    m — Tespit modunu değiştir (grayscale → hsv → combined)
    b — Arka plan çıkarma (MOG2) aç/kapa
    w — Watershed algoritması aç/kapa
    s — Anlık ekran görüntüsü kaydet
"""

import cv2
import numpy as np
import time
import threading
from datetime import datetime
from tracker import CentroidTracker, KalmanCentroidTracker
import config


class ThreadedCamera:
    """
    Arka plan thread'inde kamera okuması yapar.

    Ana thread'in kamera I/O beklemesini önler,
    böylece işleme pipeline'ı daha hızlı çalışır.
    """

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source)
        self.ret = False
        self.frame = None
        self.stopped = False
        self.lock = threading.Lock()
        # İlk frame'i oku
        self.ret, self.frame = self.cap.read()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        """Sürekli frame okuma döngüsü (arka plan thread'i)."""
        while not self.stopped:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                self.frame = frame

    def read(self):
        """En son frame'i döndür."""
        with self.lock:
            return self.ret, self.frame.copy() if self.frame is not None else None

    def set(self, prop, value):
        """Kamera özelliğini ayarla."""
        return self.cap.set(prop, value)

    def get(self, prop):
        """Kamera özelliğini oku."""
        return self.cap.get(prop)

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        """Thread'i durdur ve kamerayı serbest bırak."""
        self.stopped = True
        self.thread.join(timeout=2)
        self.cap.release()


def _apply_morphology(mask):
    """Morfolojik işlemler — küçük gürültüleri temizle."""
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (config.MORPH_KERNEL_SIZE, config.MORPH_KERNEL_SIZE)
    )
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def _mask_grayscale(frame, threshold):
    """Klasik gri tonlama eşikleme yöntemi."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (config.BLUR_KERNEL_SIZE, config.BLUR_KERNEL_SIZE), 0)
    _, mask = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY_INV)
    return _apply_morphology(mask)


def _mask_hsv(frame, threshold):
    """
    HSV renk uzayı ile siyah nesne tespiti.

    HSV, aydınlatma değişimlerine karşı çok daha dayanıklıdır çünkü
    parlaklık bilgisi (V kanalı) renk bilgisinden (H, S) ayrıdır.
    'threshold' değeri V kanalı üst sınırını ölçeklemek için kullanılır.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Eşik değerini V_MAX ile oranlı olarak kullan (tuşlarla ayarlanabilsin)
    v_max = int(config.HSV_V_MAX * (threshold / config.BLACK_THRESHOLD))
    v_max = max(1, min(255, v_max))

    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, config.HSV_S_MAX, v_max])
    mask = cv2.inRange(hsv, lower_black, upper_black)
    return _apply_morphology(mask)


def _mask_combined(frame, threshold):
    """
    HSV + Adaptif Eşiklemenin birleşimi — en güçlü yöntem.

    1) HSV ile siyah pikselleri yakalar (aydınlatma dayanıklılığı)
    2) Adaptif eşikleme ile lokal parlaklık değişimlerini yakalar
    3) İki maskeyi OR ile birleştirip hem sabit hem değişken
       aydınlatmada çalışan bir sonuç üretir
    """
    # — HSV maskesi —
    hsv_mask = _mask_hsv(frame, threshold)

    # — Adaptif eşikleme maskesi —
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (config.BLUR_KERNEL_SIZE, config.BLUR_KERNEL_SIZE), 0)
    adaptive_mask = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        config.ADAPTIVE_BLOCK_SIZE,
        config.ADAPTIVE_C
    )

    # — Birleştir: Her iki maskeden de geçen pikseller (AND = daha az gürültü) —
    combined = cv2.bitwise_and(hsv_mask, adaptive_mask)
    return _apply_morphology(combined)


# Tespit fonksiyon haritası
_DETECTION_METHODS = {
    "grayscale": _mask_grayscale,
    "hsv": _mask_hsv,
    "combined": _mask_combined,
}

# Mevcut modlar listesi (tuşla geçiş için)
_DETECTION_MODES = list(_DETECTION_METHODS.keys())


def create_black_mask(frame, threshold, mode=None, bg_subtractor=None):
    """
    Siyah nesneleri tespit eden maske oluştur.

    Args:
        frame: BGR görüntü
        threshold: Eşik değeri (0-255)
        mode: Tespit modu ("grayscale", "hsv", "combined").
              None ise config'den okunur.
        bg_subtractor: MOG2 arka plan çıkarıcı nesnesi.
                       None değilse, renk maskesi ile AND işlemi uygulanır.

    Returns:
        İkili (binary) maske
    """
    if mode is None:
        mode = config.DETECTION_MODE
    detect_fn = _DETECTION_METHODS.get(mode, _mask_grayscale)
    color_mask = detect_fn(frame, threshold)

    # MOG2 arka plan çıkarma filtresi
    if bg_subtractor is not None:
        lr = config.BG_MOG2_LEARNING_RATE
        fg_mask = bg_subtractor.apply(frame, learningRate=lr)
        # MOG2 gölgeleri 127 olarak işaretler; sadece kesin ön planı (255) al
        fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)[1]
        fg_mask = _apply_morphology(fg_mask)
        # Renk maskesi AND ön plan maskesi → sadece hareket eden siyah nesneler
        color_mask = cv2.bitwise_and(color_mask, fg_mask)

    return color_mask


def find_centroids(mask):
    """
    Maskeden konturları bul ve centroidleri hesapla.

    Args:
        mask: İkili (binary) maske

    Returns:
        centroids: [(cx, cy), ...] — centroid koordinatları listesi
        contours: Geçerli konturlar listesi (çizim için)
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    centroids = []
    valid_contours = []

    for contour in contours:
        area = cv2.contourArea(contour)

        # Minimum alan filtresi
        if area < config.MIN_CONTOUR_AREA:
            continue

        # Maksimum alan filtresi (aktifse)
        if config.MAX_CONTOUR_AREA > 0 and area > config.MAX_CONTOUR_AREA:
            continue

        # Centroid hesapla (moment kullanarak)
        M = cv2.moments(contour)
        if M["m00"] == 0:
            continue

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        centroids.append((cx, cy))
        valid_contours.append(contour)

    return centroids, valid_contours


def apply_watershed(mask, frame_for_ws):
    """
    Watershed algoritması ile bitişik nesneleri ayır.

    1) Distance Transform: Maskedeki her beyaz pikselin en yakın
       sıyah piksele mesafesini hesaplar → merkezler daha parlak olur
    2) Eşikleme ile "kesin ön plan" marker'ı oluşturur
    3) Watershed ile marker sınırlarını belirler
    4) Her marker bölgesi ayrı bir nesne olur

    Args:
        mask: İkili maske (beyaz = nesne)
        frame_for_ws: Orijinal BGR frame (watershed için gerekli)

    Returns:
        centroids: [(cx, cy), ...] — ayrıştırılmış centroidler
        contours: Kontur listesi
    """
    # 1) Distance transform
    dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    dist_max = dist_transform.max()
    if dist_max == 0:
        return [], []

    # 2) Kesin ön plan marker'ı (mesafe eşiği ile)
    thresh_val = config.WATERSHED_DIST_THRESH * dist_max
    _, sure_fg = cv2.threshold(dist_transform, thresh_val, 255, 0)
    sure_fg = np.uint8(sure_fg)

    # 3) Kesin arka plan (maske genişletilmiş hali)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_bg = cv2.dilate(mask, kernel, iterations=3)

    # 4) Bilinmeyen bölge = arka plan - ön plan
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 5) Connected components ile marker'ı etiketle
    num_labels, markers = cv2.connectedComponents(sure_fg)

    # Marker'ları 1 artır ki arka plan 0 yerine 1 olsun
    markers = markers + 1
    # Bilinmeyen bölgeleri 0 yap (Watershed bunları hesaplasın)
    markers[unknown == 255] = 0

    # 6) Watershed uygula
    if frame_for_ws.shape[:2] != mask.shape[:2]:
        ws_frame = cv2.resize(frame_for_ws, (mask.shape[1], mask.shape[0]))
    else:
        ws_frame = frame_for_ws.copy()

    markers = cv2.watershed(ws_frame, markers)

    # 7) Her marker bölgesi için centroid hesapla
    centroids = []
    valid_contours = []

    for label_id in range(2, num_labels + 1):  # 1 = arka plan, 2+ = nesneler
        label_mask = np.uint8(markers == label_id) * 255

        if cv2.countNonZero(label_mask) == 0:
            continue

        cnts, _ = cv2.findContours(label_mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue

        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)

        if area < config.MIN_CONTOUR_AREA:
            continue
        if config.MAX_CONTOUR_AREA > 0 and area > config.MAX_CONTOUR_AREA:
            continue

        M = cv2.moments(c)
        if M["m00"] == 0:
            continue

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        centroids.append((cx, cy))
        valid_contours.append(c)

    return centroids, valid_contours


def get_roi_coords(frame_h, frame_w):
    """
    ROI koordinatlarını oransal değerlerden piksel değerlerine çevir.

    Returns:
        (x1, y1, x2, y2) piksel koordinatları
    """
    x1 = int(frame_w * config.ROI_X)
    y1 = int(frame_h * config.ROI_Y)
    x2 = int(frame_w * (config.ROI_X + config.ROI_W))
    y2 = int(frame_h * (config.ROI_Y + config.ROI_H))
    # Sınırları kontrol et
    x1 = max(0, min(x1, frame_w - 1))
    y1 = max(0, min(y1, frame_h - 1))
    x2 = max(x1 + 1, min(x2, frame_w))
    y2 = max(y1 + 1, min(y2, frame_h))
    return x1, y1, x2, y2


def draw_overlay(frame, tracker_objects, contours, count, count_line_pos,
                 threshold, line_crossed, detection_mode="combined",
                 bg_enabled=False, roi_enabled=False, kalman_enabled=False,
                 fps=0.0, counting_mode="line", watershed_enabled=False,
                 static_count=0):
    """
    Görüntü üzerine bilgi ve görsel öğeleri çiz.

    Args:
        frame: BGR görüntü
        tracker_objects: {id: (cx, cy)} — takip edilen nesneler
        contours: Kontur listesi
        count: Toplam sayım
        count_line_pos: Sayım hattı piksel konumu
        threshold: Aktif eşik değeri
        line_crossed: Bu frame'de hat geçildi mi
        detection_mode: Aktif tespit modu adı
        bg_enabled: MOG2 arka plan çıkarma aktif mi
        roi_enabled: ROI ilgi alanı aktif mi
        kalman_enabled: Kalman filtreli takip aktif mi
        fps: Anlık FPS değeri
    """
    h, w = frame.shape[:2]

    # ── ROI çerçevesi çiz ──
    if roi_enabled:
        rx1, ry1, rx2, ry2 = get_roi_coords(h, w)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), config.COLOR_ROI, 2)

    # ── Konturları çiz ──
    cv2.drawContours(frame, contours, -1, config.COLOR_CONTOUR, 2)

    # ── Centroidleri çiz ──
    for object_id, centroid in tracker_objects.items():
        cx, cy = int(centroid[0]), int(centroid[1])
        # Centroid noktası
        cv2.circle(frame, (cx, cy), 6, config.COLOR_CENTROID, -1)
        # Nesne ID'si
        cv2.putText(frame, f"ID:{object_id}", (cx - 20, cy - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.COLOR_TEXT, 2)

    # ── Sayım hattı (line modunda) ──
    if counting_mode == "line":
        line_color = config.COLOR_COUNT_LINE_ACTIVE if line_crossed else config.COLOR_COUNT_LINE
        if config.COUNT_LINE_DIRECTION == "horizontal":
            cv2.line(frame, (0, count_line_pos), (w, count_line_pos), line_color, 3)
        else:
            cv2.line(frame, (count_line_pos, 0), (count_line_pos, h), line_color, 3)

    # ── Bilgi paneli (üst kısım) ──
    panel_height = 100
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, panel_height), config.COLOR_TEXT_BG, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Sayaç (büyük font)
    if counting_mode == "line":
        cv2.putText(frame, f"SAYIM: {count}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 100), 3)
    else:
        cv2.putText(frame, f"TESPIT: {static_count}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 3)

    # Aktif nesne sayısı
    active = len(tracker_objects)
    cv2.putText(frame, f"Aktif Nesne: {active}", (15, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COLOR_TEXT, 2)

    # Tespit modu + BG + Kalman durumu (sol alt panel)
    mode_colors = {"grayscale": (200, 200, 200), "hsv": (0, 200, 255), "combined": (0, 255, 150)}
    mode_color = mode_colors.get(detection_mode, (255, 255, 255))
    tags = ""
    if bg_enabled:
        tags += " +BG"
    if kalman_enabled:
        tags += " +KF"
    if roi_enabled:
        tags += " +ROI"
    if watershed_enabled:
        tags += " +WS"
    cv2.putText(frame, f"Mod: {detection_mode.upper()}{tags}", (15, 92),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, mode_color, 2)

    # Eşik değeri (sağ üst)
    cv2.putText(frame, f"Esik: {threshold}", (w - 150, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COLOR_TEXT, 2)

    # Zaman damgası (sağ üst)
    now = datetime.now().strftime("%H:%M:%S")
    cv2.putText(frame, now, (w - 150, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, config.COLOR_TEXT, 2)

    # FPS göstergesi (sağ üst)
    if config.SHOW_FPS:
        fps_color = (0, 255, 0) if fps >= 20 else (0, 255, 255) if fps >= 10 else (0, 0, 255)
        cv2.putText(frame, f"{fps:.0f} FPS", (w - 150, 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, fps_color, 2)

    # ── Talimatlar (alt kısım) ──
    instructions = "q:Cikis | r:Sifirla | +/-:Esik | m:Mod | b:BG | w:WS | s:Kaydet"
    cv2.putText(frame, instructions, (10, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

    return frame


def main():
    """Ana uygulama döngüsü."""

    print("=" * 50)
    print("  SIYAH PARCA SAYAC - Baslatiiliyor...")
    print("=" * 50)

    # ── Kamera başlat ──
    if config.THREADED_CAMERA:
        cap = ThreadedCamera(config.CAMERA_INDEX)
    else:
        cap = cv2.VideoCapture(config.CAMERA_INDEX)

    if not cap.isOpened():
        print("[HATA] Kamera acilamadi!")
        print(f"  Kamera indeksi: {config.CAMERA_INDEX}")
        print("  Kameranin bagili oldugundan emin olun.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"  Kamera cozunurlugu: {actual_w}x{actual_h}")
    print(f"  Thread'li kamera: {'AKTIF' if config.THREADED_CAMERA else 'KAPALI'}")
    print(f"  Frame atlama: {config.FRAME_SKIP}")
    print(f"  Isleme olcegi: {config.PROCESS_SCALE}")

    # ── Tracker ──
    kalman_enabled = config.KALMAN_ENABLED
    if kalman_enabled:
        tracker = KalmanCentroidTracker(
            max_disappeared=config.MAX_DISAPPEARED_FRAMES,
            max_distance=config.MAX_TRACKING_DISTANCE,
            process_noise=config.KALMAN_PROCESS_NOISE,
            measurement_noise=config.KALMAN_MEASUREMENT_NOISE
        )
    else:
        tracker = CentroidTracker(
            max_disappeared=config.MAX_DISAPPEARED_FRAMES,
            max_distance=config.MAX_TRACKING_DISTANCE
        )

    # ── Sayım değişkenleri ──
    count = 0
    counted_ids = set()
    threshold = config.BLACK_THRESHOLD
    detection_mode = config.DETECTION_MODE
    roi_enabled = config.ROI_ENABLED
    watershed_enabled = config.WATERSHED_ENABLED
    counting_mode = config.COUNTING_MODE

    # ── MOG2 Arka Plan Çıkarma ──
    bg_enabled = config.BG_SUBTRACTION_ENABLED
    bg_subtractor = None
    if bg_enabled:
        bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=config.BG_MOG2_HISTORY,
            varThreshold=config.BG_MOG2_VAR_THRESHOLD,
            detectShadows=config.BG_MOG2_DETECT_SHADOWS
        )

    # Sayım hattı konumu (piksel)
    if config.COUNT_LINE_DIRECTION == "horizontal":
        count_line_pos = int(actual_h * config.COUNT_LINE_POSITION)
    else:
        count_line_pos = int(actual_w * config.COUNT_LINE_POSITION)

    # Her nesnenin önceki frame'deki konumu (yön tespiti için)
    previous_positions = {}

    print(f"  Sayim hatti: {config.COUNT_LINE_DIRECTION} @ {count_line_pos}px")
    print(f"  Siyah esik degeri: {threshold}")
    print(f"  Tespit modu: {detection_mode}")
    print(f"  Arka plan cikarma (MOG2): {'AKTIF' if bg_enabled else 'KAPALI'}")
    print(f"  Kalman filtresi: {'AKTIF' if kalman_enabled else 'KAPALI'}")
    print(f"  Watershed: {'AKTIF' if watershed_enabled else 'KAPALI'}")
    print(f"  Sayim modu: {counting_mode}")
    print(f"  ROI: {'AKTIF' if roi_enabled else 'KAPALI'}")
    print(f"  Min kontur alani: {config.MIN_CONTOUR_AREA}px²")
    print("-" * 50)
    print("  q:Cikis | r:Sifirla | +/-:Esik | m:Mod | b:BG | w:WS | s:Kaydet")
    print("-" * 50)

    # ── FPS hesaplama değişkenleri ──
    fps = 0.0
    frame_count = 0
    fps_update_time = time.time()
    frame_idx = 0  # Frame atlama sayacı

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            # Video dosyası bittiğinde başa sar
            if isinstance(config.CAMERA_INDEX, str) and not config.THREADED_CAMERA:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            print("[HATA] Kameradan goruntu alinamadi!")
            break

        # ── Frame atlama ──
        frame_idx += 1
        if frame_idx % config.FRAME_SKIP != 0:
            continue

        # ── FPS hesapla ──
        frame_count += 1
        elapsed = time.time() - fps_update_time
        if elapsed >= 0.5:  # Her 0.5 saniyede bir güncelle
            fps = frame_count / elapsed
            frame_count = 0
            fps_update_time = time.time()

        # ── 1. ROI kırpma (aktifse) ──
        if roi_enabled:
            fh, fw = frame.shape[:2]
            rx1, ry1, rx2, ry2 = get_roi_coords(fh, fw)
            roi_frame = frame[ry1:ry2, rx1:rx2]
        else:
            roi_frame = frame
            rx1, ry1 = 0, 0

        # ── 2. İşleme ölçekleme (küçültme) ──
        scale = config.PROCESS_SCALE
        if scale < 1.0:
            proc_frame = cv2.resize(
                roi_frame, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_AREA
            )
        else:
            proc_frame = roi_frame
            scale = 1.0

        # ── 3. Siyah maske oluştur ──
        mask = create_black_mask(
            proc_frame, threshold,
            mode=detection_mode,
            bg_subtractor=bg_subtractor if bg_enabled else None
        )

        # ── 4. Centroidleri bul ──
        if watershed_enabled:
            centroids, contours = apply_watershed(mask, proc_frame)
        else:
            centroids, contours = find_centroids(mask)

        # Ölçek geri dönüştürümü + ROI offset
        if scale < 1.0:
            inv_scale = 1.0 / scale
            centroids = [(cx * inv_scale + rx1, cy * inv_scale + ry1)
                         for cx, cy in centroids]
            contours = [((c * inv_scale) + np.array([rx1, ry1])).astype(np.int32)
                        for c in contours]
        elif roi_enabled and (rx1 != 0 or ry1 != 0):
            centroids = [(cx + rx1, cy + ry1) for cx, cy in centroids]
            contours = [c + np.array([rx1, ry1]) for c in contours]

        # ── 5. Tracker güncelle ──
        objects = tracker.update(centroids)

        # ── 6. Sayım (moda göre) ──
        line_crossed = False
        static_count = len(centroids)  # Statik mod için

        if counting_mode == "line":
            for object_id, centroid in objects.items():
                cx, cy = int(centroid[0]), int(centroid[1])

                # Daha önce sayıldıysa atla
                if object_id in counted_ids:
                    # Önceki pozisyonu güncelle
                    previous_positions[object_id] = (cx, cy)
                    continue

                # Önceki pozisyon varsa yön kontrolü yap
                if object_id in previous_positions:
                    prev_cx, prev_cy = previous_positions[object_id]

                    if config.COUNT_LINE_DIRECTION == "horizontal":
                        # Yukarıdan aşağıya geçiş kontrolü
                        if prev_cy < count_line_pos and cy >= count_line_pos:
                            count += 1
                            counted_ids.add(object_id)
                            line_crossed = True
                            print(f"  [+] Parca #{count} sayildi (ID:{object_id})")
                        # Aşağıdan yukarıya geçiş kontrolü
                        elif prev_cy > count_line_pos and cy <= count_line_pos:
                            count += 1
                            counted_ids.add(object_id)
                            line_crossed = True
                            print(f"  [+] Parca #{count} sayildi (ID:{object_id})")
                    else:
                        # Soldan sağa geçiş
                        if prev_cx < count_line_pos and cx >= count_line_pos:
                            count += 1
                            counted_ids.add(object_id)
                            line_crossed = True
                            print(f"  [+] Parca #{count} sayildi (ID:{object_id})")
                        # Sağdan sola geçiş
                        elif prev_cx > count_line_pos and cx <= count_line_pos:
                            count += 1
                            counted_ids.add(object_id)
                            line_crossed = True
                            print(f"  [+] Parca #{count} sayildi (ID:{object_id})")

                previous_positions[object_id] = (cx, cy)

        # ── Kayıttan düşmüş nesneleri temizle ──
        active_ids = set(objects.keys())
        stale_ids = set(previous_positions.keys()) - active_ids
        for stale_id in stale_ids:
            del previous_positions[stale_id]
            counted_ids.discard(stale_id)

        # ── 7. Görsel overlay çiz ──
        display = draw_overlay(frame, objects, contours, count,
                               count_line_pos, threshold, line_crossed,
                               detection_mode, bg_enabled, roi_enabled,
                               kalman_enabled, fps, counting_mode,
                               watershed_enabled, static_count)

        # ── Göster ──
        cv2.imshow(config.WINDOW_NAME, display)

        # Debug: Maskeyi de göster (isteğe bağlı)
        # cv2.imshow("Maske", mask)

        # ── Klavye girişi ──
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print(f"\n  Toplam sayim: {count}")
            print("  Cikis yapiliyor...")
            break

        elif key == ord('r'):
            count = 0
            counted_ids.clear()
            previous_positions.clear()
            if kalman_enabled:
                tracker = KalmanCentroidTracker(
                    max_disappeared=config.MAX_DISAPPEARED_FRAMES,
                    max_distance=config.MAX_TRACKING_DISTANCE,
                    process_noise=config.KALMAN_PROCESS_NOISE,
                    measurement_noise=config.KALMAN_MEASUREMENT_NOISE
                )
            else:
                tracker = CentroidTracker(
                    max_disappeared=config.MAX_DISAPPEARED_FRAMES,
                    max_distance=config.MAX_TRACKING_DISTANCE
                )
            print("  [!] Sayaç sifirlandi!")

        elif key == ord('+') or key == ord('='):
            threshold = min(255, threshold + 5)
            print(f"  Esik degeri: {threshold}")

        elif key == ord('-') or key == ord('_'):
            threshold = max(0, threshold - 5)
            print(f"  Esik degeri: {threshold}")

        elif key == ord('m'):
            # Tespit modunu döngüsel olarak değiştir
            idx = _DETECTION_MODES.index(detection_mode)
            detection_mode = _DETECTION_MODES[(idx + 1) % len(_DETECTION_MODES)]
            print(f"  [!] Tespit modu: {detection_mode}")

        elif key == ord('b'):
            bg_enabled = not bg_enabled
            if bg_enabled and bg_subtractor is None:
                bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                    history=config.BG_MOG2_HISTORY,
                    varThreshold=config.BG_MOG2_VAR_THRESHOLD,
                    detectShadows=config.BG_MOG2_DETECT_SHADOWS
                )
            status = "AKTIF" if bg_enabled else "KAPALI"
            print(f"  [!] Arka plan cikarma (MOG2): {status}")

        elif key == ord('w'):
            watershed_enabled = not watershed_enabled
            status = "AKTIF" if watershed_enabled else "KAPALI"
            print(f"  [!] Watershed: {status}")

        elif key == ord('s'):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"capture_{timestamp}.png"
            cv2.imwrite(filename, frame)
            print(f"  [!] Ekran goruntusu kaydedildi: {filename}")

    # ── Temizlik ──
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
