# 🛣️ Autonomous Lane Tracker (`lane_tracker`)

Otonom sürüş ve gelişmiş sürücü destek sistemleri (ADAS) için Canny kenar çıkarımı, yamuk ilgi alanı (ROI) maskelemesi, Olasılıksal Hough Dönüşümü (`HoughLinesP`) ve eğim tabanlı şerit ekstrapolasyonu ile yol şeritlerini ve güvenli sürüş koridorunu tespit eden modüldür.

---

## 🧠 Teorik Arka Plan

1. **Canny Kenar Çıkarımı ve ROI Maskeleme:**
   Gri ton + Gaussian bulanıklaştırma sonrası Canny kenarları çıkarılır. Gökyüzü, ağaçlar ve yol dışı gürültüyü elemek için ufuk çizgisinin altını kapsayan yamuk (trapezoidal) ilgi alanı maskesi uygulanır.
2. **Olasılıksal Hough Dönüşümü (`HoughLinesP`):**
   Kenar haritasındaki doğrusal şerit parçacıkları $(x_1, y_1, x_2, y_2)$ segmentleri olarak elde edilir.
3. **Eğim Kümeleme ve Ağırlıklı Ortalama:**
   Görüntü koordinatlarında ($y$ ekseni aşağı doğru artar):
   - **Sol Şerit:** Negatif eğime ($m < -0.35$) sahiptir.
   - **Sağ Şerit:** Pozitif eğime ($m > +0.35$) sahiptir.
   Segment uzunluğuna göre ağırlıklı ortalama eğim ve kesişim değeri hesaplanarak tabandan ufuk çizgisine kadar sürekli şerit doğruları çıkarılır.
4. **Şerit Koridoru Poligonu:**
   Sol ve sağ şerit bulunduğunda aralarındaki alan yarı saydam yeşil poligonla, sol şerit camgöbeği (cyan), sağ şerit kehribar (amber) çizgiyle işaretlenir.

---

## 🔄 İşlem Boru Hattı

```mermaid
flowchart LR
    A["Yol Görüntüsü"] --> B["Gri Ton + Gaussian Blur"]
    B --> C["Canny Kenar Çıkarımı"]
    C --> D["Yamuk ROI Maskesi"]
    D --> E["HoughLinesP + Eğim Ayrımı"]
    E --> F["Ekstrapolasyon + Şerit Koridoru"]
```

---

## 💻 Kullanım ve CLI Örnekleri

```powershell
# Sentetik veya örnek otoyol sahnesi ile headless demo
python projects/lane_tracker/lane_tracker.py --demo --output out_lanes.png

# Kendi yol fotoğrafınızla şerit takibi
python projects/lane_tracker/lane_tracker.py --input path/to/road.jpg --output out_road_lanes.png
```

### Python API

```python
from projects.lane_tracker.lane_tracker import track_lanes

result = track_lanes(road_image)
# result anahtarları: "annotated", "left_line", "right_line", "edges"
```
