# VisionMaster Benchmark Paketi (`benchmarks/`)

Bu dizin, **VisionMaster** çekirdek bilgisayarla görü boru hatlarının (ISP, uzamsal/frekans filtreleme, öznitelik çıkarımı, bölütleme, 3B stereo derinlik, yoğun optik akış ve 8×8 DCT sıkıştırma) **deterministik `480×640` sentetik sahneler** üzerinde duvar saati gecikme (wall-clock latency) ve çıktı kalite metriklerini ölçmek için hazırlanmıştır.

---

## 1. Ölçüm Metodolojisi

- **Girdi Sahnesi:** `np.random.default_rng(42)` ile üretilen deterministik `480×640` BGR/gri sahne, stereo kaydırılmış çift (`dx = 12 px`) ve hareket kaydırılmış ardışık kare (`dx = 4.5 px, dy = -2.0 px`).
- **Isınma ve Tekrar:** Her boru hattı **1 ısınma (warmup)** koşusunun ardından **5 ölçüm** koşusu yapar; raporlanan ana metrik **medyan gecikmedir (`ms`)** (`time.perf_counter()`). Ayrıca minimum ve maksimum süreler de kaydedilir.
- **Başsız ve Unicode-Güvenli Çalışma:** `MPLBACKEND=Agg` ve UTF-8 çıktı yazımı (`Path.write_text(..., encoding="utf-8")`) zorunludur; hiçbir GUI penceresi açılmaz.

---

## 2. Kapsanan Boru Hatları

| Kategori | Boru Hattı | Ölçülen Çıktı İstatistiği |
| :--- | :--- | :--- |
| **00 Camera ISP** | Bayer RGGB Demosaicing (`opencv` vs `bilinear`) | Çıktı boyutu ve referansa göre PSNR (dB) |
| **02 Filters** | `Box (5×5)`, `Gaussian (5×5)`, `Median (5×5)`, `Bilateral (d=9)` | Ortalama ve standart sapma |
| **02 Filters** | 2D DFT Lowpass (`cutoff=40`, Gaussian maske) | Çıktı boyutu ve ortalama yoğunluk |
| **03 Features** | `ORB` vs `SIFT` (`n_features=500`) | Çıkarılan anahtar nokta sayısı ve tanımlayıcı boyutu |
| **04 Segmentation** | `Otsu`, `Adaptive (Gaussian)`, `Niblack (15, k=-0.2)` | Eşik değeri (`T`) ve ön plan piksel oranı (%) |
| **06 3D Geometry** | Stereo `SGBM` (`src.geometry3d` veya `cv2.StereoSGBM_create`) | Geçerli eşitsizlik oranı (%) ve medyan eşitsizlik (px) |
| **07 Tracking** | Farneback Yoğun Optik Akış (`src.tracking` veya `cv2.calcOpticalFlowFarneback`) | Ortalama akış vektörü (`mean_dx`, `mean_dy` px) |
| **Compression** | 8×8 Blok `cv2.dct` / Kuantalama / `cv2.idct` (`Q=20, 50, 85`) | PSNR (dB) ve sıfır olmayan katsayı oranı (%) |

---

## 3. Çalıştırma Komutları

Doğrudan çalıştırma:

```powershell
python benchmarks/run_benchmarks.py
python benchmarks/run_benchmarks.py --output benchmarks/latest_results.md
```

Birleşik VisionMaster CLI üzerinden çalıştırma:

```powershell
python visionmaster_cli.py benchmark
python visionmaster_cli.py benchmark --output benchmarks/latest_results.md
```

---

## 4. Yorumlama Notları

- **ORB vs SIFT:** İkili (binary) BRIEF tabanlı ORB tanımlayıcısı tipik olarak kayan noktalı 128-boyutlu SIFT tanımlayıcısından belirgin şekilde daha hızlıdır; buna karşılık SIFT ölçek ve aydınlatma değişimlerinde daha yüksek eşleşme kararlılığı sunar.
- **Bilateral vs Gaussian:** Ayrılabilir (separable) 2D Gauss bulanıklaştırma $O(k)$ karmaşıklığa sahipken kenar koruyan Bilateral filtre $O(d^2)$ maliyetlidir.
- **8×8 DCT Kalite/Sıkıştırma Dengesi:** `Q=20 → Q=50 → Q=85` yönünde gidildikçe sıfır olmayan katsayı oranı ve yeniden oluşturma PSNR değeri artar.
