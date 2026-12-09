# VisionMaster Bilgisayarlı Görü Sözlüğü (Glossary)

Bu sözlük; kamera fiziği, ISP boru hattı, ön işleme, uzamsal/frekans filtreleme, öznitelik çıkarımı, morfoloji, derin öğrenme, 3B çoklu görünüm geometrisi, durum takibi ve kalite metrikleri alanlarındaki **100+ temel terimi** Türkçe-İngilizce karşılıkları, özlü matematiksel/mühendislik tanımları ve **VisionMaster modül referanslarıyla (`Modül 00`–`07`)** bir araya getirir.

---

## İçindekiler

1. [Kamera Fiziği, Optik ve ISP (`Modül 00`)](#1-kamera-fiziği-optik-ve-isp-modül-00)
2. [Ön İşleme, Renk Uzayları ve İnterpolasyon (`Modül 01`)](#2-ön-işleme-renk-uzayları-ve-i̇nterpolasyon-modül-01)
3. [Uzamsal ve Frekans Alanı Filtreleme (`Modül 02`)](#3-uzamsal-ve-frekans-alanı-filtreleme-modül-02)
4. [Öznitelik Çıkarımı ve Geometrik Tespit (`Modül 03`)](#4-öznitelik-çıkarımı-ve-geometrik-tespit-modül-03)
5. [Morfoloji ve Bölütleme (`Modül 04`)](#5-morfoloji-ve-bölütleme-modül-04)
6. [Yapay Zeka, Dedektörler ve Kalite Metrikleri (`Modül 05`)](#6-yapay-zeka-dedektörler-ve-kalite-metrikleri-modül-05)
7. [3B Geometri, Homografi ve Stereo Görme (`Modül 06`)](#7-3b-geometri-homografi-ve-stereo-görme-modül-06)
8. [Hareket Analizi, Optik Akış ve Takip (`Modül 07`)](#8-hareket-analizi-optik-akış-ve-takip-modül-07)

---

## 1. Kamera Fiziği, Optik ve ISP (`Modül 00`)

| Türkçe Terim | İngilizce Karşılığı | Tanım ve Matematiksel / Mühendislik Özeti | Modül |
| :--- | :--- | :--- | :--- |
| **Alan Derinliği** | Depth of Field (DoF) | Kabul edilebilir netlik sınırları içinde kalan en yakın ($D_{\text{near}}$) ve en uzak ($D_{\text{far}}$) mesafe aralığı: $\text{DoF} = D_{\text{far}} - D_{\text{near}}$. | `Modül 00` |
| **Bayer Renk Filtre Dizisi** | Bayer CFA (Color Filter Array) | Tek kanallı sensör piksellerini $2\times 2$ hücrelerde %50 Yeşil, %25 Kırmızı, %25 Mavi filtreleyen mozaik düzen (`RGGB`, `BGGR`, `GRBG`, `GBRG`). | `Modül 00` |
| **Beyaz Dengesi** | White Balance (AWB) | Farklı renk sıcaklıklarındaki ışık kaynakları altında beyaz nesnelerin nötr ($R \approx G \approx B$) görünmesi için kanal kazançlarını ölçekleme (ör. Gray World). | `Modül 00` |
| **Brown-Conrady Bozulması** | Brown-Conrady Lens Distortion | Radyal ($k_1, k_2, k_3$) ve teğetsel ($p_1, p_2$) terimlerle fıçı ($k_1<0$), yastık ($k_1>0$) ve merkezkaç lens eğriliğini modelleyen denklem takımı. | `Modül 00` |
| **CCD vs CMOS Sensör** | CCD vs CMOS Sensor | CCD yükü tek ADC'ye kaydırırken CMOS piksel/sütun düzeyinde paralel ADC okur; CMOS düşük güç ve yüksek FPS avantajı sunar. | `Modül 00` |
| **Diyafram Sayısı (f-stop)** | Aperture / f-number ($N$) | Odak uzaklığının giriş açıklığı çapına oranı: $N = f / D$. Sensör ışık akısı $1/N^2$ ile orantılıdır. | `Modül 00` |
| **Dışsal Matris** | Extrinsic Matrix ($[R \mid \mathbf{t}]$) | 3B dünya koordinatlarını kamera koordinat sistemine dönüştüren dönme ($R \in SO(3)$) ve öteleme ($\mathbf{t} \in \mathbb{R}^3$) matrisi. | `Modül 00` |
| **Gama Kodlaması** | Gamma Encoding | Doğrusal sensör parlaklığını insan algısına ve ekranlara uyarlamak için uygulanan doğrusal olmayan güç yasası: $V_{\text{out}} = V_{\text{in}}^{1/\gamma}$ ($\gamma \approx 2.2$). | `Modül 00` |
| **Görüş Alanı** | Field of View (FoV) | Sensörün algıladığı açısal genişlik: $\text{HFOV} = 2\arctan(W / (2f_x))$. | `Modül 00` |
| **Hiperfokal Mesafe** | Hyperfocal Distance ($H$) | Odaklandığında $H/2$'den sonsuza kadar tüm nesnelerin kabul edilebilir netlikte kaldığı mesafe: $H = \frac{f^2}{Nc} + f$. | `Modül 00` |
| **İçsel Kamera Matrisi** | Intrinsic Matrix ($K$) | Piksel cinsinden odak uzaklıkları $(f_x, f_y)$ ve ana nokta $(c_x, c_y)$ parametrelerini tutan $3\times 3$ üst üçgensel projeksiyon matrisi. | `Modül 00` |
| **İğne Deliği Kamera Modeli** | Pinhole Camera Model | Mercek kalınlığını ihmal ederek 3B noktayı $s\mathbf{p} = K[R\mid \mathbf{t}]\mathbf{P}_w$ homojen projeksiyonuyla 2B düzleme eşleyen ideal model. | `Modül 00` |
| **İnce Mercek Denklemi** | Thin Lens Equation | Odak ($f$), nesne ($d_o$) ve görüntü ($d_i$) mesafelerini bağlayan Gauss formülü: $\frac{1}{f} = \frac{1}{d_o} + \frac{1}{d_i}$. | `Modül 00` |
| **ISP Boru Hattı** | Image Signal Processor Pipeline | Ham Bayer sensör verisini siyah seviye, demosaicing, gürültü azaltma, AWB, renk matrisi ve gama aşamalarından geçirerek RGB'ye çeviren zincir. | `Modül 00` |
| **Karışıklık Dairesi** | Circle of Confusion (CoC, $c$) | Odak dışı bir noktanın sensör üzerinde yine de "keskin" algılandığı azami bulanıklık diski çapı. | `Modül 00` |
| **Kuantum Verimliliği** | Quantum Efficiency (QE) | Belirli dalga boyunda sensöre çarpan fotonların elektrona dönüşüm oranı ($\text{e}^- / \text{foton}$). | `Modül 00` |
| **Mozaik Çözme (Demosaicing)** | Bayer Demosaicing | Seyrek Bayer CFA tek kanallı görüntüsünden komşu pikseller arası enterpolasyonla tam 3 kanallı BGR/RGB görüntü üretimi. | `Modül 00` |
| **Rolling vs Global Shutter** | Rolling vs Global Shutter | Global shutter tüm pikselleri eşzamanlı pozlarken rolling shutter satırları sırayla okur; hızlı harekette jöle/eğilme (skew) üretir. | `Modül 00` |
| **Sinyal-Gürültü Oranı** | Signal-to-Noise Ratio (SNR) | Foton atış (shot) ve okuma (read) gürültüsüne karşı sinyal gücü: $\text{SNR}_{\text{dB}} = 20 \log_{10}(\mu_{\text{signal}} / \sigma_{\text{noise}})$. | `Modül 00` |
| **Zhang Kamera Kalibrasyonu** | Zhang's Camera Calibration | Farklı açılardan çekilen düzlemsel satranç tahtası görünümlerinden homografi + doğrusal olmayan optimizasyonla $K$ ve distorsiyonu kestirme yöntemi. | `Modül 00` |

---

## 2. Ön İşleme, Renk Uzayları ve İnterpolasyon (`Modül 01`)

| Türkçe Terim | İngilizce Karşılığı | Tanım ve Matematiksel / Mühendislik Özeti | Modül |
| :--- | :--- | :--- | :--- |
| **BGR vs RGB** | BGR vs RGB Channel Order | OpenCV varsayılan olarak kanal sırasını Mavi-Yeşil-Kırmızı (`BGR`) saklar; Matplotlib/PIL ve çoğu derin öğrenme modeli `RGB` bekler. | `Modül 01` |
| **Bikübik İnterpolasyon** | Bicubic Interpolation | $4\times 4$ (16 komşu) piksel üzerinden kübik polinom ağırlıklarıyla yumuşak ama keskinliği koruyan yeniden örnekleme (`INTER_CUBIC`). | `Modül 01` |
| **Bilineer İnterpolasyon** | Bilinear Interpolation | En yakın $2\times 2$ (4 komşu) pikselin ağırlıklı ortalamasıyla alt-piksel değer hesaplama (`INTER_LINEAR`). | `Modül 01` |
| **Bit Derinliği ve Kuantalama** | Bit Depth & Quantization | Piksel yoğunluğunun kaç bit ile temsil edildiği (`uint8`: 0–255, `uint16`: 0–65535); düşük bit derinliği şeritlenmeye (banding) yol açar. | `Modül 01` |
| **CIE LAB Renk Uzayı** | CIE L\*a\*b\* Color Space | Parlaklığı ($L^*$) renk karşıtlıklarından ($a^*$: yeşil-kırmızı, $b^*$: mavi-sarı) algısal olarak düzgün biçimde ayıran uzay. | `Modül 01` |
| **CLAHE** | Contrast Limited Adaptive Histogram Equalization | Görüntüyü bloklara (tiles) ayırıp her blokta histogram eşitleyen ve `clipLimit` ile gürültü patlamasını sınırlayan yerel kontrast artırma yöntemi. | `Modül 01` |
| **Dinamik Aralık** | Dynamic Range | Sensörün doyuma ulaşmadan yakalayabileceği en parlak ve en karanlık ışık yoğunluğu oranı: $\text{DR} = 20\log_{10}(\text{FWC} / \sigma_{\text{read}})$. | `Modül 01` |
| **En Yakın Komşu İnterpolasyonu** | Nearest-Neighbor Interpolation | Alt-piksel koordinatına en yakın tam sayı piksel değerini kopyalayan ($O(1)$) hızlı ama bloklu yeniden örnekleme (`INTER_NEAREST`). | `Modül 01` |
| **Gama Arama Tablosu (LUT)** | Gamma Look-Up Table | 256 elemanlı ön hesaplanmış dizi üzerinden $O(1)$ tablo okumasıyla gama/kontrast dönüşümü uygulama. | `Modül 01` |
| **Histogram Eşitleme** | Histogram Equalization | Kümülatif dağılım fonksiyonunu (CDF) kullanarak yoğunluk dağılımını $[0, 255]$ aralığına yayan küresel kontrast artırma tekniği. | `Modül 01` |
| **HSV Renk Uzayı** | Hue-Saturation-Value | Renk tonu ($H$), doygunluk ($S$) ve parlaklık ($V$) bileşenleriyle aydınlanma değişimlerine karşı renk tabanlı maskelemeyi kolaylaştıran silindirik uzay. | `Modül 01` |
| **YCrCb Renk Uzayı** | YCrCb (Luminance-Chrominance) | Parlaklık ($Y$) ile kırmızı/mavi renk farkı ($C_r, C_b$) kanallarını ayırarak JPEG sıkıştırma ve renk alt-örneklemesinde kullanılır. | `Modül 01` |

---

## 3. Uzamsal ve Frekans Alanı Filtreleme (`Modül 02`)

| Türkçe Terim | İngilizce Karşılığı | Tanım ve Matematiksel / Mühendislik Özeti | Modül |
| :--- | :--- | :--- | :--- |
| **2B Ayrık Fourier Dönüşümü** | 2D Discrete Fourier Transform (2D DFT) | Görüntüyü uzamsal $(x,y)$ alanından frekans $(u,v)$ bileşenlerine ayrıştıran dönüşüm; FFT ile $O(MN \log(MN))$ karmaşıklıkta hesaplanır. | `Modül 02` |
| **2B Konvolüsyon** | 2D Convolution | $K$ çekirdeğinin ters çevrilerek görüntü üzerinde kaydırılıp iç çarpımının alınması: $(I * K)(x,y) = \sum_{i,j} I(x-i, y-j)K(i,j)$. | `Modül 02` |
| **Alçak Geçiren Filtre** | Lowpass Filter (LPF) | Yüksek frekanslı gürültü ve ince detayları bastırıp alçak frekanslı düzgün bölgeleri geçiren filtre (ör. Gauss bulanıklaştırma). | `Modül 02` |
| **Ayrılabilir Konvolüsyon** | Separable Convolution | $k\times k$ matrisin $\mathbf{v}\mathbf{h}^T$ dış çarpımına ayrılabilmesi sayesinde maliyeti $O(k^2)$'den $O(2k)$'ye düşüren teknik. | `Modül 02` |
| **Bant Geçiren Filtre** | Bandpass Filter (BPF) | Yalnızca belirli $[D_{\text{low}}, D_{\text{high}}]$ frekans bandındaki yapıları geçirip hem DC bileşeni hem yüksek gürültüyü bastıran filtre. | `Modül 02` |
| **Bilateral Filtre** | Bilateral Filter | Hem uzamsal uzaklık ($\sigma_s$) hem yoğunluk farkı ($\sigma_r$) ağırlıklarını çarparak kenarları koruyup gürültüyü yumuşatan doğrusal olmayan filtre. | `Modül 02` |
| **Çapraz Korelasyon** | Cross-Correlation | Çekirdeği ters çevirmeden şablon eşleme ve benzerlik ölçümü yapan kaydırmalı iç çarpım: $(I \star K)(x,y) = \sum_{i,j} I(x+i, y+j)K(i,j)$. | `Modül 02` |
| **Gauss Çekirdeği** | Gaussian Kernel | İzotropik çan eğrisi ağırlıklı düzleştirme çekirdeği: $G_\sigma(x,y) = \frac{1}{Z}\exp(-(x^2+y^2)/(2\sigma^2))$. | `Modül 02` |
| **Kutu Filtresi** | Box (Mean) Filter | Tüm elemanları $1/k^2$ olan basit ortalama filtresi; integral görüntü ile çekirdek boyutundan bağımsız $O(1)$/piksel maliyetle çalışabilir. | `Modül 02` |
| **Medyan Filtre** | Median Filter | Pencere içindeki piksellerin ortancasını alarak tuz-biber (impulse) gürültüsünü kenarları bozmadan yok eden doğrusal olmayan sıra istatistiği filtresi. | `Modül 02` |
| **Örtüşme ve Nyquist Teoremi** | Aliasing & Nyquist-Shannon Theorem | Örnekleme frekansı en yüksek sinyal frekansının iki katından ($f_s < 2 f_{\max}$) düşük olduğunda oluşan yüksek frekans katlanması ve moiré artefaktı. | `Modül 02` |
| **Yüksek Geçiren Filtre** | Highpass Filter (HPF) | Alçak frekanslı arka planı bastırıp kenar ve keskin geçişleri vurgulayan frekans maskesi. | `Modül 02` |
| **Unsharp Masking** | Unsharp Masking | Bulanıklaştırılmış görüntüyü orijinalden çıkarıp detay katmanını $\alpha$ katsayısıyla geri ekleyen keskinleştirme: $I_{\text{sharp}} = I + \alpha(I - G_\sigma * I)$. | `Modül 02` |

---

## 4. Öznitelik Çıkarımı ve Geometrik Tespit (`Modül 03`)

| Türkçe Terim | İngilizce Karşılığı | Tanım ve Matematiksel / Mühendislik Özeti | Modül |
| :--- | :--- | :--- | :--- |
| **Anahtar Nokta ve Tanımlayıcı** | Keypoint & Descriptor | Konum/ölçek/yönelim içeren belirgin nokta (keypoint) ile çevresindeki doku/gradyan örüntüsünü kodlayan sabit boyutlu vektör (descriptor). | `Modül 03` |
| **BFMatcher** | Brute-Force Matcher | İki görüntüdeki tanımlayıcılar arasında L2 (SIFT) veya Hamming (ORB) mesafesini tüm çiftler için hesaplayıp en yakın eşleşmeleri bulan eşleyici. | `Modül 03` |
| **BRIEF Tanımlayıcısı** | Binary Robust Independent Elementary Features | Düzleştirilmiş yama içi rastgele piksel çifti karşılaştırmalarından 256-bitlik ikili vektör üreten ve Hamming mesafesiyle çok hızlı eşlenen tanımlayıcı. | `Modül 03` |
| **Canny Kenar Dedektörü** | Canny Edge Detector | Gauss yumuşatma + gradyan büyüklüğü/yönü + inceltme (NMS) + çift eşikli histerezis takibiyle tek piksellik temiz kenarlar üreten algoritma. | `Modül 03` |
| **FAST Köşe Dedektörü** | Features from Accelerated Segment Test | Merkez piksel çevresindeki 16 piksellik çemberde art arda $N$ pikselin belirgin şekilde parlak veya koyu olmasını test eden yüksek hızlı köşe bulucu. | `Modül 03` |
| **Harris Köşe Dedektörü** | Harris Corner Detector | Yapı tensörü $M = \sum w [I_x^2, I_x I_y; I_x I_y, I_y^2]$ üzerinden $R = \det(M) - k(\operatorname{tr}(M))^2$ yanıtıyla her yönde büyük gradyanlı köşeleri bulan yöntem. | `Modül 03` |
| **Hough Dönüşümü** | Hough Transform | Görüntü piksellerini parametre uzayında oylamaya dönüştürerek ($\rho = x\cos\theta + y\sin\theta$ doğrular veya $(x-a)^2+(y-b)^2=r^2$ daireler) gürültüye dayanıklı şekil tespiti. | `Modül 03` |
| **Kenar İnceltme (NMS)** | Edge Non-Maximum Suppression | Gradyan yönündeki iki komşusundan büyük olmayan pikselleri sıfırlayarak kalın kenar sırtlarını 1 piksel genişliğine indirme. | `Modül 03` |
| **Kontur** | Contour | Aynı yoğunluk veya renk sınırına sahip bağlı noktaların kapalı veya açık eğri dizisi (`cv2.findContours`). | `Modül 03` |
| **Lowe Oran Testi** | Lowe's Ratio Test | En yakın eşleşme mesafesinin ikinci en yakın eşleşmeye oranını ($d_1 < r \cdot d_2$, tipik $r=0.75$) sınayarak belirsiz/yanlış eşleşmeleri eleme. | `Modül 03` |
| **ORB** | Oriented FAST and Rotated BRIEF | Yönelim atanmış FAST anahtar noktaları ile yönlendirilmiş (steered) BRIEF ikili tanımlayıcılarını birleştiren lisanssız, gerçek zamanlı algoritma. | `Modül 03` |
| **Scharr Operatörü** | Scharr Operator | $3\times 3$ pencerede Sobel'e göre dönme simetrisi (rotational symmetry) hatasını minimize eden $[-3,0,3; -10,0,10; -3,0,3]$ gradyan çekirdeği. | `Modül 03` |
| **SIFT** | Scale-Invariant Feature Transform | Fark-of-Gauss (DoG) piramidinde ölçek-değişmez anahtar noktalar ve $4\times 4\times 8 = 128$-boyutlu gradyan histogramı tanımlayıcısı üreten algoritma. | `Modül 03` |
| **Sobel Operatörü** | Sobel Operator | Bir eksende Gauss düzleştirmesi, dik eksende merkezi fark türevi uygulayan $3\times 3$ ayrılabilir birinci türev (gradyan) çekirdeği. | `Modül 03` |

---

## 5. Morfoloji ve Bölütleme (`Modül 04`)

| Türkçe Terim | İngilizce Karşılığı | Tanım ve Matematiksel / Mühendislik Özeti | Modül |
| :--- | :--- | :--- | :--- |
| **Açma (Opening)** | Morphological Opening | Önce aşındırma sonra genişleme ($A \circ B = (A \ominus B) \oplus B$); beyaz küçük gürültü beneklerini ve ince çıkıntıları temizler. | `Modül 04` |
| **Adaptif Eşikleme** | Adaptive Thresholding | Her piksel için $b\times b$ yerel komşuluk ortalaması veya Gauss ağırlıklı ortalamasından $C$ sabiti çıkarılarak belirlenen lokal eşik ($T(x,y) = \mu(x,y) - C$). | `Modül 04` |
| **Aşındırma (Erosion)** | Morphological Erosion | Yapısal eleman $B$'nin tamamen ön plan içinde kaldığı merkezleri koruyarak ($A \ominus B$) nesne sınırlarını daraltan operatör. | `Modül 04` |
| **Bağlı Bileşen Etiketleme** | Connected Components | 4- veya 8-komşuluk ilişkisine göre birbirine temas eden ikili ön plan piksellerine benzersiz tam sayı kimlik (ID) atama. | `Modül 04` |
| **Genişleme (Dilation)** | Morphological Dilation | Yapısal eleman $B$'nin en az bir ön plan pikseliyle kesiştiği merkezleri ön plana katarak ($A \oplus B$) nesneleri büyüten ve boşlukları dolduran operatör. | `Modül 04` |
| **GrabCut** | GrabCut Segmentation | Ön/arka plan için Gauss Karışım Modelleri (GMM) ve min-cut / max-flow graf optimizasyonunu yinelemeli çalıştıran yarı otomatik bölütleme. | `Modül 04` |
| **Hit-or-Miss Dönüşümü** | Hit-or-Miss Transform | Ön plan ($B_1$) ve arka plan ($B_2$) şablonlarını eşzamanlı arayarak ikili görüntülerde belirli piksel örüntülerini/uç noktaları tespit eden operatör. | `Modül 04` |
| **Kapama (Closing)** | Morphological Closing | Önce genişleme sonra aşındırma ($A \bullet B = (A \oplus B) \ominus B$); nesne içindeki küçük siyah delikleri ve dar yarıkları kapatır. | `Modül 04` |
| **Mesafe Dönüşümü** | Distance Transform | Her ön plan pikselinin en yakın arka plan (sıfır) pikseline olan Öklid/L1 uzaklığını hesaplayarak Watershed tohumlarını çıkaran dönüşüm. | `Modül 04` |
| **Morfolojik Gradyan** | Morphological Gradient | Genişleme ile aşındırma arasındaki fark ($(A \oplus B) - (A \ominus B)$); ikili veya gri tonlu nesne sınırlarını çıkarır. | `Modül 04` |
| **Niblack Eşikleme** | Niblack Thresholding | Düşük kontrastlı veya gölgeli belgelerde yerel ortalama ve standart sapmayı kullanan eşikleme: $T(x,y) = \mu(x,y) + k \cdot \sigma(x,y)$. | `Modül 04` |
| **Otsu Eşiklemesi** | Otsu's Thresholding | Bimodal yoğunluk histogramında sınıflar arası varyansı ($\sigma_B^2(t) = w_0 w_1 (\mu_0 - \mu_1)^2$) maksimize eden otomatik küresel eşik seçimi. | `Modül 04` |
| **Watershed Bölütlemesi** | Watershed Segmentation | Gradyan veya ters mesafe haritasını topografik yüzey kabul edip tohum havzalarından yükselerek temas eden nesneleri ayıran algoritma. | `Modül 04` |
| **Yapısal Eleman** | Structuring Element | Morfolojik operatörlerin yerel komşuluk şeklini belirleyen ikili/tamsayılı küçük çekirdek (dikdörtgen, elips, artı). | `Modül 04` |

---

## 6. Yapay Zeka, Dedektörler ve Kalite Metrikleri (`Modül 05`)

| Türkçe Terim | İngilizce Karşılığı | Tanım ve Matematiksel / Mühendislik Özeti | Modül |
| :--- | :--- | :--- | :--- |
| **Çapa Kutusu / Çapasız Kafa** | Anchor Box / Anchor-Free Head | Eski YOLO/SSD sürümleri ön tanımlı kutu oranları (anchor) üzerinden sapma öğrenirken, modern YOLOv8+ doğrudan merkez/sınır mesafesi tahmin eder. | `Modül 05` |
| **Duyarlılık ve Kesinlik** | Recall & Precision | $\text{Precision} = \frac{\text{TP}}{\text{TP}+\text{FP}}$ (tahminlerin doğruluğu), $\text{Recall} = \frac{\text{TP}}{\text{TP}+\text{FN}}$ (gerçek nesneleri yakalama oranı). | `Modül 05` |
| **Haar Benzeri Öznitelikler** | Haar-like Features | Dikdörtgensel komşu bölgelerin piksel toplam farklarıyla yüz/göz gibi kontrast örüntülerini yakalayan Viola-Jones öznitelikleri. | `Modül 05` |
| **HOG (Yönlendirilmiş Gradyan Histogramı)** | Histogram of Oriented Gradients | Görüntüyü $8\times 8$ hücrelere ve $2\times 2$ L2-normalize bloklara bölerek kenar yönelim dağılımını çıkaran, SVM ile yaya tespitinde kullanılan tanımlayıcı. | `Modül 05` |
| **İntegral Görüntü** | Integral Image (Summed-Area Table) | $II(x,y) = \sum_{i\le x, j\le y} I(i,j)$ ön hesaplamasıyla herhangi bir dikdörtgen bölgenin toplamını yalnızca 4 dizi okumasıyla ($O(1)$) veren yapı. | `Modül 05` |
| **IoU (Kesişim / Birleşim)** | Intersection over Union | İki sınırlayıcı kutunun örtüşme oranı: $\text{IoU}(A,B) = \frac{|A \cap B|}{|A \cup B|} \in [0, 1]$. NMS ve mAP değerlendirmesinin temelidir. | `Modül 05` |
| **Letterbox Dolgulama** | Letterbox Padding | Görüntüyü en-boy oranını (aspect ratio) bozmadan hedef ağ giriş boyutuna (ör. $640\times 640$) ölçekleyip kalan kenarları sabit renkle doldurma. | `Modül 05` |
| **mAP (Ortalama Kesinlik Ortalaması)** | Mean Average Precision | Precision-Recall eğrisi altındaki alanın (AP) tüm sınıflar ve IoU eşikleri (ör. `mAP@0.5`, `mAP@0.5:0.95`) üzerinden ortalaması. | `Modül 05` |
| **NMS (Maksimum Olmayan Bastırma)** | Non-Maximum Suppression | Çakışan tahmin kutularını güven skoruna göre sıralayıp yüksek IoU'ya sahip tekrarlı kutuları eleyen son işleme adımı. | `Modül 05` |
| **ONNX / OpenCV DNN** | ONNX & OpenCV DNN Module | PyTorch/TensorFlow modellerini harici derin öğrenme çalışma zamanına ihtiyaç duymadan C++/Python'da çalıştırmayı sağlayan çıkarım arayüzü. | `Modül 05` |
| **PSNR** | Peak Signal-to-Noise Ratio | Sıkıştırma veya gürültü giderme sonrası yeniden oluşturma kalitesi: $\text{PSNR} = 10\log_{10}(255^2 / \text{MSE})\text{ dB}$. | `Modül 05` |
| **SSIM** | Structural Similarity Index | Parlaklık ($l$), kontrast ($c$) ve yapı ($s$) bileşenlerini yerel pencerelerde karşılaştırarak insan görsel algısına MSE'den daha yakın kalite ölçütü verir. | `Modül 05` |
| **YOLO Son İşleme** | YOLO Post-processing | Ağın ham çıkış tensörünü sınıf olasılıkları, güven eşiği filtrelemesi, kutu koordinat çözümü ve NMS'ten geçirerek nihai tespitlere dönüştürme. | `Modül 05` |

---

## 7. 3B Geometri, Homografi ve Stereo Görme (`Modül 06`)

| Türkçe Terim | İngilizce Karşılığı | Tanım ve Matematiksel / Mühendislik Özeti | Modül |
| :--- | :--- | :--- | :--- |
| **Demet Ayarlama** | Bundle Adjustment | Tüm 3B nokta koordinatlarını ve kamera pozlarını yeniden projeksiyon hatasını ($\sum \|\mathbf{x}_{ij} - \pi(K, R_i, \mathbf{t}_i, \mathbf{X}_j)\|^2$) minimize edecek şekilde birlikte optimize etme. | `Modül 06` |
| **Epipolar Geometri** | Epipolar Geometry | İki kamera merkezi ile 3B noktanın oluşturduğu epipolar düzlem ve karşılık gelen noktanın ikinci görüntüde bulunması gereken epipolar doğru kısıtı. | `Modül 06` |
| **Eşitsizlik (Disparite)** | Disparity ($d$) | Doğrultulmuş stereo çiftte aynı 3B noktanın sol ve sağ görüntülerdeki yatay piksel farkı ($d = u_L - u_R$); derinlikle ters orantılıdır ($Z = fB/d$). | `Modül 06` |
| **Fundamental Matris** | Fundamental Matrix ($F$) | Kalibre edilmemiş iki görüntü arasında piksel koordinatları için epipolar kısıtı sağlayan rank-2 $3\times 3$ matris: $\mathbf{p}'^T F \mathbf{p} = 0$. | `Modül 06` |
| **Essential Matris** | Essential Matrix ($E$) | Kalibre edilmiş kameralarda normalize koordinatları bağlayan $3\times 3$ matris: $E = [\mathbf{t}]_\times R = K'^T F K$. | `Modül 06` |
| **Homografi** | Homography ($H$) | Düzlemsel bir sahneyi veya saf kamera dönüşünü bir görüntü düzleminden diğerine eşleyen 8 serbestlik dereceli $3\times 3$ projektif dönüşüm ($\mathbf{p}' \sim H\mathbf{p}$). | `Modül 06` |
| **PnP (Perspective-n-Point)** | PnP Pose Estimation | Bilinen $N$ adet 3B nokta ve onların 2B görüntü eşlenikleri ile içsel matris $K$ verilmişken kamera pozunu ($R, \mathbf{t}$) çözme problemi. | `Modül 06` |
| **RANSAC** | Random Sample Consensus | Aykırı değerlere (outliers) rağmen minimum örneklem setlerinden model (ör. $H$ veya $F$) hipotezleyip en fazla içsel destekçi (inlier) toplayanı seçen gürbüz kestirici. | `Modül 06` |
| **SGBM** | Semi-Global Block Matching | Piksel düzeyinde eşleme maliyetini çok yönlü (genelde 8 yol) düzgünlük cezalarıyla ($P_1, P_2$) dinamik programlama ile birleştiren stereo eşitsizlik algoritması. | `Modül 06` |
| **Stereo Doğrultma** | Stereo Rectification | Sol ve sağ görüntüleri epipolar doğrular yatay tarama satırlarına paralel olacak şekilde ortak sanal düzleme döndürüp yeniden örnekleyen işlem. | `Modül 06` |
| **Taban Mesafesi** | Stereo Baseline ($B$) | İki stereo kameranın optik merkezleri arasındaki fiziksel mesafe; büyüdükçe uzak mesafe derinlik çözünürlüğü artar ancak örtüşme (occlusion) büyür. | `Modül 06` |
| **Üçgenleme** | Triangulation | İki veya daha fazla kalibre edilmiş kameradan gelen eşlenik ışınların kesişiminden (DLT/SVD ile) 3B dünya noktasını hesaplama. | `Modül 06` |

---

## 8. Hareket Analizi, Optik Akış ve Takip (`Modül 07`)

| Türkçe Terim | İngilizce Karşılığı | Tanım ve Matematiksel / Mühendislik Özeti | Modül |
| :--- | :--- | :--- | :--- |
| **Açıklık Problemi** | Aperture Problem | Yerel küçük bir pencerede tek bir kenar boyunca hareketin yalnızca kenara dik bileşeninin gözlenebilmesi, teğet bileşenin belirsiz kalması. | `Modül 07` |
| **Arka Plan Çıkarımı** | Background Subtraction (MOG2 / KNN) | Piksel bazında uyarlanabilir Gauss karışımı veya $k$-en yakın komşu arka plan modeli kurup hareketli ön plan maskesi üretme. | `Modül 07` |
| **Durum Geçiş ve Kovaryans Matrisi** | State Transition ($F$) & Covariance ($P$) | Kalman filtresinde sistemin bir sonraki adımdaki beklenen durumunu ($\hat{x}_{k|k-1} = F x_{k-1}$) ve kestirim belirsizliğini ($P$) modelleyen matrisler. | `Modül 07` |
| **Farneback Optik Akışı** | Farneback Dense Optical Flow | Görüntü piksellerinin komşuluğunu kuadratik polinomlarla ($f(\mathbf{x}) \approx \mathbf{x}^T A \mathbf{x} + \mathbf{b}^T \mathbf{x} + c$) modelleyerek tüm kare için yoğun $(u, v)$ akış alanı hesaplayan yöntem. | `Modül 07` |
| **Kalman Filtresi** | Kalman Filter | Doğrusal dinamik ve Gauss gürültüsü varsayımı altında tahmin (predict) ve ölçüm güncellemesi (update) adımlarıyla optimum durum kestirimi yapan özyinelemeli filtre. | `Modül 07` |
| **Lucas-Kanade Optik Akışı** | Lucas-Kanade Sparse Optical Flow | Küçük yerel pencerede akışın sabit olduğu varsayımıyla aşırı belirlenmiş $I_x u + I_y v + I_t = 0$ sistemini en küçük karelerle çözen seyrek takip algoritması. | `Modül 07` |
| **Macar Algoritması** | Hungarian Algorithm | Çoklu nesne takibinde (SORT/ByteTrack) mevcut izler ile yeni tespitler arasındaki maliyet matrisini (IoU/Mahalanobis) $O(N^3)$'te optimal eşleyen atama algoritması. | `Modül 07` |
| **Optik Akış** | Optical Flow | Ardışık iki görüntü karesi arasında parlaklık örüntülerinin görünür 2B piksel hız alanı $\mathbf{w} = (u, v)^T$. | `Modül 07` |
| **Parçacık Filtresi** | Particle Filter (Sequential Monte Carlo) | Doğrusal olmayan ve Gauss dışı durum dağılımlarını ağırlıklı rastgele örneklem (parçacık) bulutuyla takip eden olasılıksal filtre. | `Modül 07` |
| **Parlaklık Sabitliği Varsayımı** | Brightness Constancy Assumption | Bir nesne noktasının ardışık kareler arasında yoğunluğunu koruduğu varsayımı ($I(x+u, y+v, t+1) = I(x, y, t)$) ve birinci mertebe Taylor açılımı: $I_x u + I_y v + I_t = 0$. | `Modül 07` |
