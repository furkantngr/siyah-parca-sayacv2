"""
Centroid Tabanlı Nesne Takipçisi
=================================
Nesneleri frame'ler arası takip eder.
Öklid mesafesi ile centroidleri eşleştirir.

İki tracker sınıfı sunar:
  - CentroidTracker      : Basit centroid eşleştirme
  - KalmanCentroidTracker : Kalman filtreli centroid takibi
"""

from collections import OrderedDict
import numpy as np
from scipy.spatial import distance as dist
import cv2


class CentroidTracker:
    """
    Basit centroid tabanlı nesne takip algoritması.

    Her frame'de tespit edilen nesnelerin centroidleri hesaplanır
    ve önceki frame'deki centroidlerle eşleştirilir.
    """

    def __init__(self, max_disappeared=40, max_distance=80):
        """
        Args:
            max_disappeared: Bir nesne bu kadar frame görünmezse kayıttan düşer
            max_distance: İki centroid arası max mesafe (piksel)
        """
        self.next_object_id = 0
        self.objects = OrderedDict()       # {id: centroid}
        self.disappeared = OrderedDict()   # {id: kayıp_frame_sayısı}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid):
        """Yeni nesne kaydet."""
        self.objects[self.next_object_id] = centroid
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        """Nesneyi kayıttan düşür."""
        del self.objects[object_id]
        del self.disappeared[object_id]

    def update(self, centroids):
        """
        Yeni frame'deki centroidlerle takipçiyi güncelle.

        Args:
            centroids: [(cx, cy), ...] listesi — bu frame'deki centroidler

        Returns:
            OrderedDict: {nesne_id: (cx, cy)} — güncel nesne konumları
        """
        # Hiç centroid yoksa: tüm mevcut nesnelerin kayıp sayacını artır
        if len(centroids) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.array(centroids)

        # Hiç kayıtlı nesne yoksa: tüm centroidleri yeni nesne olarak kaydet
        if len(self.objects) == 0:
            for centroid in input_centroids:
                self.register(centroid)
            return self.objects

        # Mevcut nesnelerin ID'leri ve centroidleri
        object_ids = list(self.objects.keys())
        object_centroids = np.array(list(self.objects.values()))

        # Tüm mevcut-yeni centroid çiftleri arası mesafe matrisi
        D = dist.cdist(object_centroids, input_centroids)

        # En küçük mesafeye göre sırala (satır bazında)
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for (row, col) in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue

            # Mesafe çok büyükse eşleştirme yapma
            if D[row, col] > self.max_distance:
                continue

            object_id = object_ids[row]
            self.objects[object_id] = input_centroids[col]
            self.disappeared[object_id] = 0

            used_rows.add(row)
            used_cols.add(col)

        # Eşleşmeyen mevcut nesneler → kayıp sayacı artır
        unused_rows = set(range(D.shape[0])) - used_rows
        for row in unused_rows:
            object_id = object_ids[row]
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] > self.max_disappeared:
                self.deregister(object_id)

        # Eşleşmeyen yeni centroidler → yeni nesne olarak kaydet
        unused_cols = set(range(D.shape[1])) - used_cols
        for col in unused_cols:
            self.register(input_centroids[col])

        return self.objects


class KalmanCentroidTracker:
    """
    Kalman filtreli centroid takipçisi.

    Her nesne için ayrı bir Kalman filtresi tutulur.
    Nesne kısa süreli kaybolduğunda, Kalman filtresi pozisyonunu
    tahmin eder (constant-velocity model). Bu sayede:
      - Hızlı hareket eden nesnelerde daha iyi eşleşme
      - Kısa süreli oklüzyonlarda pozisyon tahmini
      - Daha az ID atlaması
    """

    def __init__(self, max_disappeared=40, max_distance=80,
                 process_noise=1e-2, measurement_noise=1e-1):
        """
        Args:
            max_disappeared: Kayıp frame sınırı
            max_distance: Centroid eşleştirme max mesafe (piksel)
            process_noise: Kalman süreç gürültüsü (düşük = daha yumuşak)
            measurement_noise: Kalman ölçüm gürültüsü (düşük = ölçüme güven)
        """
        self.next_object_id = 0
        self.objects = OrderedDict()         # {id: np.array([cx, cy])}
        self.kalman_filters = OrderedDict()  # {id: cv2.KalmanFilter}
        self.disappeared = OrderedDict()
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

    def _create_kalman(self, cx, cy):
        """Yeni bir Kalman filtresi oluştur (sabit hız modeli: x, y, vx, vy)."""
        kf = cv2.KalmanFilter(4, 2)  # 4 state, 2 measurement

        # Geçiş matrisi (F) — sabit hız: x' = x + vx, y' = y + vy
        kf.transitionMatrix = np.array([
            [1, 0, 1, 0],
            [0, 1, 0, 1],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float32)

        # Ölçüm matrisi (H) — sadece x, y gözlemlenir
        kf.measurementMatrix = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float32)

        # Süreç gürültüsü (Q)
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * self.process_noise

        # Ölçüm gürültüsü (R)
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * self.measurement_noise

        # Hata kovaryansı (P) — başlangıçta yüksek belirsizlik
        kf.errorCovPost = np.eye(4, dtype=np.float32)

        # Başlangıç durumu
        kf.statePost = np.array([[cx], [cy], [0], [0]], dtype=np.float32)

        return kf

    def register(self, centroid):
        """Yeni nesne kaydet ve Kalman filtresi oluştur."""
        cx, cy = float(centroid[0]), float(centroid[1])
        self.objects[self.next_object_id] = np.array([cx, cy])
        self.kalman_filters[self.next_object_id] = self._create_kalman(cx, cy)
        self.disappeared[self.next_object_id] = 0
        self.next_object_id += 1

    def deregister(self, object_id):
        """Nesneyi ve Kalman filtresini kayıttan düşür."""
        del self.objects[object_id]
        del self.kalman_filters[object_id]
        del self.disappeared[object_id]

    def _predict(self, object_id):
        """Kalman tahmini al."""
        kf = self.kalman_filters[object_id]
        prediction = kf.predict()
        return np.array([prediction[0, 0], prediction[1, 0]])

    def _correct(self, object_id, measurement):
        """Kalman filtresini ölçümle düzelt."""
        kf = self.kalman_filters[object_id]
        m = np.array([[np.float32(measurement[0])],
                       [np.float32(measurement[1])]])
        kf.correct(m)
        state = kf.statePost
        return np.array([state[0, 0], state[1, 0]])

    def update(self, centroids):
        """
        Yeni frame'deki centroidlerle takipçiyi güncelle.

        Kalman filtreleri ile tahmin ve düzeltme adımlarını uygular.

        Args:
            centroids: [(cx, cy), ...] listesi

        Returns:
            OrderedDict: {nesne_id: (cx, cy)} — güncel nesne konumları
        """
        # Tüm mevcut nesneler için Kalman tahmin adımı
        predicted_positions = OrderedDict()
        for object_id in list(self.objects.keys()):
            predicted_positions[object_id] = self._predict(object_id)

        # Hiç centroid yoksa: tahminleri kullan, kayıp sayacı artır
        if len(centroids) == 0:
            for object_id in list(self.disappeared.keys()):
                self.objects[object_id] = predicted_positions.get(
                    object_id, self.objects[object_id]
                )
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.array(centroids)

        # Hiç kayıtlı nesne yoksa: tüm centroidleri yeni nesne olarak kaydet
        if len(self.objects) == 0:
            for centroid in input_centroids:
                self.register(centroid)
            return self.objects

        # Tahmini konumları kullanarak mesafe matrisi oluştur
        object_ids = list(predicted_positions.keys())
        pred_centroids = np.array(list(predicted_positions.values()))
        D = dist.cdist(pred_centroids, input_centroids)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for (row, col) in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self.max_distance:
                continue

            object_id = object_ids[row]
            # Kalman düzeltme adımı → gerçek ölçümle güncelle
            corrected = self._correct(object_id, input_centroids[col])
            self.objects[object_id] = corrected
            self.disappeared[object_id] = 0

            used_rows.add(row)
            used_cols.add(col)

        # Eşleşmeyen mevcut nesneler → tahmini konum kullan
        unused_rows = set(range(D.shape[0])) - used_rows
        for row in unused_rows:
            object_id = object_ids[row]
            self.objects[object_id] = predicted_positions[object_id]
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] > self.max_disappeared:
                self.deregister(object_id)

        # Eşleşmeyen yeni centroidler → yeni nesne olarak kaydet
        unused_cols = set(range(D.shape[1])) - used_cols
        for col in unused_cols:
            self.register(input_centroids[col])

        return self.objects
