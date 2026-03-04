# Siyah Parça Sayaç 🏭

Üretim hattından çıkan siyah parçaları tepegöz kamera ile otomatik sayan bilgisayarlı görü uygulaması.

## 🔧 Kurulum

```bash
# 1. Sanal ortam oluştur (önerilir)
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/Mac

# 2. Bağımlılıkları kur
pip install -r requirements.txt
```

## 🚀 Kullanım

```bash
python counter.py
```

### Klavye Kısayolları

| Tuş | İşlev |
|-----|-------|
| `q` | Çıkış |
| `r` | Sayacı sıfırla |
| `+` | Eşik değerini artır (daha açık tonları da algıla) |
| `-` | Eşik değerini azalt (sadece çok koyu nesneler) |
| `s` | Anlık ekran görüntüsü kaydet |

## ⚙️ Ayarlar

Tüm ayarlar `config.py` dosyasında bulunur:

| Ayar | Varsayılan | Açıklama |
|------|-----------|----------|
| `CAMERA_INDEX` | `0` | Kamera indeksi (veya video dosya yolu) |
| `BLACK_THRESHOLD` | `60` | Siyah renk eşik değeri (0-255) |
| `MIN_CONTOUR_AREA` | `3000` | Minimum nesne alanı (piksel²) |
| `COUNT_LINE_POSITION` | `0.5` | Sayım hattı konumu (0.0-1.0) |
| `COUNT_LINE_DIRECTION` | `horizontal` | Sayım hattı yönü |

### Video Dosyasından Test

Kamera yerine bir video dosyası kullanmak için `config.py`'de:

```python
CAMERA_INDEX = "test_video.mp4"
```

## 📐 Nasıl Çalışır?

```
Kamera → Gri Tonlama → Bulanıklaştırma → Eşikleme → Morfoloji → Kontur Tespiti → Takip → Sayım
```

1. **Görüntü Yakalama**: Kameradan canlı görüntü alınır
2. **Ön İşleme**: Gaussian blur ile gürültü azaltılır
3. **Siyah Tespit**: Grayscale eşikleme ile siyah nesneler izole edilir
4. **Morfoloji**: Açma/kapama ile gürültü temizlenir
5. **Kontur Tespiti**: Nesne sınırları bulunur
6. **Centroid Takibi**: Nesneler frame'ler arası takip edilir
7. **Sayım**: Nesne sayım hattını geçtiğinde sayaç artar

## 🔍 Sorun Giderme

- **Kamera açılmıyor**: `CAMERA_INDEX` değerini kontrol edin (0, 1, 2...)
- **Çok fazla gürültü**: `MIN_CONTOUR_AREA` değerini artırın
- **Nesneler tespit edilmiyor**: `BLACK_THRESHOLD` değerini artırın (ör: 80-100)
- **Çift sayım**: `MAX_TRACKING_DISTANCE` ve `COUNT_LINE_TOLERANCE` değerlerini ayarlayın
