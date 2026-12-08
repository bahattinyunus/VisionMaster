# 🚨 Motion Detector (`motion_detector`)

Arka plan farkı (background baseline differencing), morfolojik gürültü temizleme ve kontur analizi ile görüntü dizilerindeki hareketli nesneleri tespit edip sınırlayıcı kutular (bounding box) ve hareket alanı metriği üreten güvenlik/gözetim modülüdür.

---

## 🧠 Teorik Arka Plan

1. **Arka Plan Modelleme ve Fark Alma (`absdiff`):**
   İlk kareyle başlatılan arka plan referansı (`bg_model`) her yeni kareyle karşılaştırılır:
   $$D_t(x, y) = |I_t(x, y) - B_t(x, y)|$$
   Yavaş aydınlatma değişimlerine uyum sağlamak için arka plan `accumulateWeighted` ($\alpha = 0.02$) ile güncellenir.
2. **Eşikleme ve Morfolojik Temizlik:**
   - İkili eşikleme (`THRESH_BINARY`) fark piksellerini ayırır.
   - **Opening (`MORPH_OPEN`):** Sensör titreşimi veya tek piksel gürültülerini temizler.
   - **Dilation:** Parçalı algılanan hareketli nesne kısımlarını tek bir bütün konturda birleştirir.
3. **Kontur Alan Filtreleme (`min_area`):**
   `min_area` eşiğinin altındaki küçük titreşimler elenir; geçerli hedefler için `(x, y, w, h)` kutuları ve toplam hareket alanı (`motion_area`) hesaplanır.

---

## 🔄 İşlem Boru Hattı

```mermaid
flowchart LR
    A["Kare Dizisi"] --> B["Gri Ton + Gaussian Blur"]
    B --> C["Arka Plan Farkı (absdiff)"]
    C --> D["Eşikleme + Opening + Dilation"]
    D --> E["Kontur Çıkarımı & min_area Filtresi"]
    E --> F["Sınırlayıcı Kutu + HUD Çizimi"]
```

---

## 💻 Kullanım ve CLI Örnekleri

```powershell
# Sentetik veya örnek hareket dizisi ile headless demo
python projects/motion_detector/detector.py --demo --output out_motion.png

# Kendi kare klasörünüzle analiz
python projects/motion_detector/detector.py --frames-dir data/samples/motion_frames --min-area 300 --output out_frames.png

# Kamera (webcam) üzerinden kısa yakalama ve tespit
python projects/motion_detector/detector.py --camera 0 --output out_cam.png
```

### Python API

```python
from projects.motion_detector.detector import detect_motion_sequence

results = detect_motion_sequence(frames, min_area=300)
# Her öğe: {"frame_index": int, "boxes": list[tuple], "motion_area": float, "annotated": np.ndarray}
```
