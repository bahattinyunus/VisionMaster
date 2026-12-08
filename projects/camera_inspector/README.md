# 📸 Camera Pipeline Inspector (`camera_inspector`)

Dijital bir kamera sensörünün ham ışık yakalamasından (Bayer RAW) son kullanıcıya ulaşan renkli görüntüye kadar geçirdiği tüm sinyal işleme aşamalarını (**ISP — Image Signal Processor**) ve optik lens bozulmalarını görselleştiren modüler analiz aracıdır.

---

## 🧠 Teorik Arka Plan

1. **Bayer Renk Filtresi Dizisi (RGGB CFA):**
   Kamera sensörlerindeki her piksel yalnızca tek bir dalga boyunu (Kırmızı, Yeşil veya Mavi) ölçer. İnsan gözünün parlaklık (luminance) hassasiyetini taklit etmek için `2x2` blokta iki Yeşil, bir Kırmızı ve bir Mavi hücre (`RGGB`) kullanılır.
2. **ISO Sensör Gürültüsü (Shot + Read Noise):**
   ISO kazancı artırıldıkça foton sayımındaki istatistiksel sapma (**Poisson Shot Noise**) ve sensör okuma devresi kaynaklı termal sapma (**Gaussian Read Noise**) yükselir.
3. **ISP Rekonstrüksiyon Boru Hattı:**
   - **Demosaicing:** Eksik renk kanallarının komşu piksellerden enterpolasyonu.
   - **Gürültü Azaltma (Denoising):** Kenarları koruyarak renk/parlaklık gürültüsünü bastırma.
   - **Otomatik Beyaz Dengesi (AWB — Gray World):** Sahne ortalamasını nötr griye çekerek renk sıcaklığı sapmasını düzeltme.
   - **Keskinleştirme (Unsharp Mask):** Enterpolasyon yumuşamasını telafi etme.
4. **Radyal Lens Bozulması ($k_1$):**
   Optik mercek eğriliği nedeniyle merkezden uzaklaştıkça ($r^2 = x_n^2 + y_n^2$) fıçı ($k_1 < 0$) veya yastık ($k_1 > 0$) şeklinde geometrik bükülme oluşur.

---

## 🔄 İşlem Boru Hattı

```mermaid
flowchart LR
    A["Orijinal BGR Görüntü"] --> B["Bayer RGGB Ham Veri (raw)"]
    B --> C["ISO Gürültüsü Ekleme (noisy)"]
    C --> D["ISP Boru Hattı (Demosaic + Denoise + AWB)"]
    D --> E["Radyal Lens Bozulması (k1)"]
    E --> F["2x2 Karşılaştırma Montajı"]
```

---

## 💻 Kullanım ve CLI Örnekleri

Tüm örnekler **headless (ekransız)** ortamda güvenle çalışır ve Unicode dosya yollarını destekler.

```powershell
# Sentetik veya örnek renk kartı ile demo çalıştır
python projects/camera_inspector/inspector.py --demo --output out_inspector.png

# Kendi görüntünüzle yüksek ISO ve güçlü fıçı bozulması testi
python projects/camera_inspector/inspector.py --input path/to/image.jpg --iso 3200 --k1 -0.35 --output out_high_iso.png
```

### Python API

```python
from projects.camera_inspector.inspector import inspect_camera_pipeline

res = inspect_camera_pipeline(image, iso=800, k1=-0.22)
# res anahtarları: "raw", "noisy", "isp_final", "distorted", "montage"
```
