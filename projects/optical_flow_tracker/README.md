# 🌊 Optical Flow Tracker (`optical_flow_tracker`)

Ardışık video/görüntü kareleri boyunca hareket vektörlerini ve nesne yörüngesini üç farklı katmanda analiz eden takip aracıdır: **Farneback yoğun optik akış**, **Lucas-Kanade (PyrLK) seyrek nokta takibi** ve **2B sabit hızlı Kalman filtresi** yörünge yumuşatma.

---

## 🧠 Teorik Arka Plan

1. **Optik Akış Denklemi (Parlaklık Sabitliği):**
   İki ardışık kare arasında bir pikselin parlaklığının değişmediği varsayımıyla ($I(x, y, t) \approx I(x + dx, y + dy, t + dt)$) temel optik akış kısıtı elde edilir:
   $$I_x u + I_y v + I_t = 0$$
2. **Farneback Yoğun Optik Akış (Dense Flow):**
   Her piksel komşuluğunu ikinci dereceden polinomlarla modelleyerek tüm görüntü için yoğun $(u, v)$ hız vektör alanı üretir. Yön açı ($H$) ve hız büyüklüğü ($V$) ile **HSV renk uzayında** görselleştirilir.
3. **Lucas-Kanade Seyrek Takip (PyrLK):**
   `goodFeaturesToTrack` (Shi-Tomasi köşe dedektörü) ile seçilen belirgin anahtar noktaları piramit tabanlı yerel pencereler içinde kareler boyunca izler.
4. **2B Sabit Hızlı Kalman Filtresi:**
   Durum vektörü $\mathbf{x}_k = [x, y, v_x, v_y]^T$ olan doğrusal Kalman filtresi; yoğun akış kütle merkezinden gelen gürültülü konum ölçümlerini tahmin-güncelleme döngüsüyle yumuşatarak kararlı bir nesne yörüngesi üretir.

---

## 🔄 İşlem Boru Hattı

```mermaid
flowchart LR
    A["Sıralı Kare Dizisi"] --> B["Farneback Yoğun Akış (HSV)"]
    A --> C["Lucas-Kanade Seyrek Köşe Takibi"]
    B --> D["Hareketli Bölge Kütle Merkezi"]
    D --> E["2B Sabit Hızlı Kalman Filtresi"]
    C --> F["2x2 Karşılaştırma Montajı"]
    E --> F
```

---

## 💻 Kullanım ve CLI Örnekleri

Tüm örnekler **headless (ekransız)** ortamda güvenle çalışır ve Türkçe karakter içeren Unicode dosya yollarını destekler.

```powershell
# data/samples/motion_frames veya sentetik dizi ile demo çalıştır
python projects/optical_flow_tracker/flow_tracker.py --demo --output out_flow.png

# Kendi kare dizininizle çalıştırın
python projects/optical_flow_tracker/flow_tracker.py --frames-dir path/to/frames --output out_custom_flow.png
```

### Python API

```python
from projects.optical_flow_tracker.flow_tracker import analyze_optical_flow_sequence

res = analyze_optical_flow_sequence(frames)
# res anahtarları: "flow_hsv", "kalman_trajectory", "annotated", "montage"
```
