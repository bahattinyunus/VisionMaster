# VisionMaster Bilgisayarlı Görü ve Kamera Mühendisliği Mülakat Soruları (42 Soru)

Bu rehber, gerçek dünya **Computer Vision & Camera Engineering** teknik mülakatlarında karşılaşılan **42 soruyu** 6 ana kategoride (her kategoride 7 soru) formüller, algoritma seçimleri ve mühendislik ödünleşimleriyle (tradeoff) birlikte sunar.

---

## Kategori 1: Kamera Teknolojisi, Optik & ISP (Soru 1–7)

### 1. İnce mercek denklemine göre nesne odak mesafesine yaklaştıkça görüntü düzlemi neden uzaklaşır ve bunun sabit odaklı (fixed-focus) kameralardaki sonucu nedir?
- **Cevap:** İnce mercek denklemi $\frac{1}{f} = \frac{1}{d_o} + \frac{1}{d_i} \implies d_i = \frac{f d_o}{d_o - f}$ şeklindedir. Nesne yaklaştıkça ($d_o \to f^+$) payda küçülür ve net görüntü oluşumu için gereken $d_i$ büyür. Sabit odaklı bir kamerada sensör konumu ($d_i \approx f$) sabit olduğundan, yakın nesnelerin odak noktası sensör arkasına düşer; sensör üzerinde nokta yerine **Karışıklık Dairesi (CoC)** çapı büyür ve görüntü bulanıklaşır. Çözüm olarak odak hiperfokal mesafeye ($H = \frac{f^2}{Nc} + f$) kurulur veya diyafram kısılarak ($N$ artırılarak) alan derinliği genişletilir.

### 2. Bayer renk filtre dizisinde (CFA) neden piksellerin %50'si yeşil, %25'i kırmızı ve %25'i mavidir? Demosaicing aşamasında hangi artefaktlar doğar?
- **Cevap:** İnsan görsel sisteminin parlaklık (luminance) algısı ~555 nm civarındaki yeşil dalga boylarına çok duyarlıdır; dolayısıyla keskinlik ve uzamsal çözünürlüğün büyük kısmını yeşil kanal taşır. Her $2\times 2$ blokta 2 yeşil piksel kullanmak uzamsal örneklemeyi artırır. Eksik renk kanallarını tahmin eden **demosaicing** sırasında yüksek frekanslı keskin kenarlarda **fermuar etkisi (zippering)**, **renk harelenmesi (color moiré)** ve yanlış renk (false color) artefaktları oluşabilir; kenar yönüne duyarlı (edge-aware) enterpolasyon bu etkiyi basit bilineer enterpolasyona göre ciddi ölçüde azaltır.

### 3. ISP boru hattında beyaz dengesi (AWB) ve gama kodlaması ($\gamma \approx 2.2$) hangi sırada uygulanmalıdır ve neden?
- **Cevap:** Beyaz dengesi **doğrusal (linear) ham sensör uzayında** gama kodlamasından **önce** uygulanmalıdır. Çünkü farklı renk sıcaklıklarında sahneye düşen foton akısı fiziksel olarak doğrusaldır: $\mathbf{I}_{\text{wb}} = \operatorname{diag}(g_R, g_G, g_B)\,\mathbf{I}_{\text{linear}}$. Gama ($V^{1/\gamma}$) doğrusal olmayan bir güç dönüşümü olduğundan, gama sonrası çarpımsal kanal ölçeklemesi gölgeler ile parlak bölgeler arasında renk kaymasına (hue shift) yol açar.

### 4. Shot noise (foton gürültüsü) ile Read noise (okuma gürültüsü) arasındaki fiziksel fark nedir ve ISO artışının SNR'ye etkisi nasıldır?
- **Cevap:** **Shot noise**, fotonların sensöre gelişinin Poisson sürecine uymasından kaynaklanır; standart sapması sinyal seviyesinin kareköküyle büyür ($\sigma_{\text{shot}} = \sqrt{N_{\text{photon}}}$) ve bu nedenle göreceli gürültü yüksek ışıkta azalır ($\text{SNR}_{\text{shot}} \propto \sqrt{N}$). **Read noise** ise piksel amplifikatörü ve ADC devresinin sabit taban gürültüsüdür ($\sigma_{\text{read}}$, düşük ışıkta baskındır). ISO'yu artırmak analog/dijital kazancı ($G$) yükseltir; hem sinyali hem shot/read gürültüsünü büyütür, ek foton toplamaz. Bu yüzden yüksek ISO düşük ışıkta dinamik aralığı daraltır ve parlak bölgelerin erken kırpılmasına (clipping) neden olur.

### 5. Rolling shutter bir CMOS kamerada yüksek hızla hareket eden dikey bir direk neden eğik görünür? Ne zaman Global Shutter şarttır?
- **Cevap:** Rolling shutter tüm satırları aynı anda değil, üstten alta $\Delta t_{\text{row}}$ aralıklarla sırayla pozlar ve okur. $y$. satır, 0. satırdan $t(y) = y \cdot \Delta t_{\text{row}}$ kadar sonra pozlandığı için yatay hızla ($v_x$) hareket eden dikey bir cisim $y$. satırda $\Delta x(y) = v_x \cdot y \cdot \Delta t_{\text{row}}$ kadar kayar ve eğik (skew) görünür. Yüksek hızlı konveyör hatları, drone/VO (Visual Odometry) sistemleri, senkronize multi-kamera stereo düzenekleri ve darbeli (strobe) endüstriyel aydınlatmada **Global Shutter** zorunludur.

### 6. Brown-Conrady distorsiyon modelinde $k_1, k_2, k_3$ ve $p_1, p_2$ katsayıları neleri temsil eder? Kalibrasyon sonrası `cv2.undistort` görüş alanını neden daraltır?
- **Cevap:** $k_1, k_2, k_3$ **radyal distorsiyonu** ($r^2 = x^2+y^2$ cinsinden fıçı $k_1<0$ veya yastık $k_1>0$ bükülmesini), $p_1, p_2$ ise lens elemanlarının sensör düzlemine tam paralel olmamasından doğan **teğetsel (decentering) distorsiyonu** modeller. Fıçı bozulmalı bir görüntüyü düzleştirdiğinizde köşeler dışa doğru açılır ve dikdörtgen çerçevede siyah/geçersiz kenar bölgeleri oluşur. `cv2.getOptimalNewCameraMatrix(..., alpha=0)` ile tüm siyah bölgeler kırpıldığında etkin görüş alanı (FOV) daralır (`alpha=1` ise tüm pikseller korunur ama siyah kenarlar kalır).

### 7. Zhang satranç tahtası kalibrasyonunda neden tek bir görüntü yeterli değildir ve en az 10–20 farklı açı önerilir?
- **Cevap:** Düzlemsel bir hedef tek bir pozda $3\times 3$ homografi $H$ ile 8 serbestlik derecesi (DoF) verir; ancak içsel matriste ($f_x, f_y, s, c_x, c_y$) 5 bilinmeyen ve pozda ($R, \mathbf{t}$) 6 bilinmeyen vardır. Homografi sütunlarının ortonormalliği ($R$'nin sütunları birim diktir) her görüntü başına içsel parametrelere **yalnızca 2 kısıt** sağlar. Sadece 5 içsel parametre için bile en az 3 farklı düzlemsel görünüm gerekir. Ayrıca radyal/teğetsel distorsiyon parametrelerini ve derinlik boyunca hassasiyeti ayrıştırmak için hedefin görüntünün köşelerini de kapladığı, farklı eğim (tilt/pitch/yaw) ve mesafelerde 10–20 görünüm şarttır.

---

## Kategori 2: Ön İşleme, Renk Uzayları & Frekans Alanı (Soru 8–14)

### 8. Parlaklık değişimlerine duyarlı olmayan renk tabanlı nesne takibi için neden RGB yerine HSV veya CIE LAB tercih edilir?
- **Cevap:** RGB uzayında $R, G, B$ bileşenlerinin üçü birden aydınlanma şiddetine bağlıdır; gölge düştüğünde üç kanal aynı anda düşer ve eşikleme bozulur. **HSV**, renk tonunu ($H$) ve saflığını ($S$) parlaklıktan ($V$) ayırır; gölgede $V$ değişse de $H$ büyük ölçüde sabit kalır. **CIE LAB** ise $L^*$ (algısal parlaklık) ile renk karşıtlıklarını ($a^*, b^*$) ayırır ve Öklid mesafesi ($\Delta E$) insan renk algısı farkıyla orantılıdır.

### 9. Küresel histogram eşitleme ile CLAHE arasındaki fark nedir? `clipLimit` parametresi neyi kontrol eder?
- **Cevap:** Küresel histogram eşitleme tek bir CDF kullanır; bu yüzden yerel karanlık bölgelerdeki detayı açarken aydınlık bölgeleri patlatabilir ve homojen arka plandaki gürültüyü aşırı güçlendirir. **CLAHE**, görüntüyü $M\times N$ küçük bloklara (ör. `8x8` tile) böler ve her blokta histogramı eşitlemeden önce bin yüksekliklerini `clipLimit` eşiğinde kırpar; kırpılan piksel sayısını tüm binlere eşit dağıtır ve blok sınırlarını bilineer enterpolasyonla yumuşatır. `clipLimit` büyüdükçe kontrast artar ancak gürültü amplifikasyonu da yükselir.

### 10. Görüntü küçültürken (`downsampling`) neden `INTER_LINEAR` yerine `INTER_AREA` kullanılmalıdır? Nyquist teoremi açısından açıklayın.
- **Cevap:** Bir görüntüyü $k$ kat küçültmek örnekleme frekansını $k$ kat düşürür. Nyquist sınırının ($f_s / 2$) üzerindeki yüksek frekanslar önceden alçak geçiren bir filtreyle bastırılmazsa **aliasing** (örtüşme / moiré / tırtıklanma) oluşur. `INTER_LINEAR` yalnızca $2\times 2$ komşuluğa bakar ve küçültme oranından bağımsızdır; yüksek frekansları süzemez. `INTER_AREA` ise hedef piksele düşen tüm kaynak piksel alanının ortalamasını alarak doğal bir kutu alçak geçiren (anti-aliasing) filtre uygular.

### 11. 2B Konvolüsyon teoremine göre uzamsal alanda büyük bir $31\times 31$ çekirdek yerine neden frekans alanında (2D FFT) çarpım daha hızlı olabilir?
- **Cevap:** Doğrudan 2B konvolüsyonun karmaşıklığı $M\times N$ görüntü ve $k\times k$ çekirdek için $O(MNk^2)$'dir. 2D FFT ile frekans alanına geçiş $O(MN \log(MN))$, spektrum çarpımı $O(MN)$ ve ters FFT $O(MN \log(MN))$ sürer. Çekirdek ayrılabilir değilse ve $k^2 \gg \log(MN)$ ise (ör. büyük yönelimli PSF veya hareket bulanıklığı çekirdekleri), frekans alanı çok daha hızlıdır. (Not: Çekirdek ayrılabilir ise $O(2MNk)$ uzamsal konvolüsyon yine rekabetçidir.)

### 12. Frekans alanında ideal (keskin basamak) alçak geçiren filtre neden uzamsal görüntüde "ringing" (halkalanma) artefaktı üretir?
- **Cevap:** Frekans alanındaki yarıçapı $D_0$ olan ideal bir silindir/disk maskenin ters Fourier dönüşümü uzamsal alanda sonsuz destekli ve salınımlı bir **Sinc / Bessel ($J_1(r)/r$)** fonksiyonudur. Görüntüdeki keskin kenarların bu salınımlı çekirdekle konvolüsyonu, kenarların paralelinde sahte dalgalanmalar (**Gibbs / ringing artefaktı**) oluşturur. Frekans maskesi olarak **Gaussian** kullanıldığında ters dönüşümü de uzamsal alanda pozitif ve salınımsız bir Gaussian olduğundan ringing tamamen ortadan kalkar.

### 13. Bilateral filtre hangi durumlarda Gauss filtresinden üstündür, ne zaman başarısız olur ve maliyeti nedir?
- **Cevap:** Bilateral filtre çekirdek ağırlığını uzamsal mesafe $G_{\sigma_s}(\|\mathbf{p}-\mathbf{q}\|)$ ile yoğunluk farkının $G_{\sigma_r}(|I(\mathbf{p})-I(\mathbf{q})|)$ çarpımıyla belirler. Bu sayede düz bölgelerdeki gürültüyü yumuşatırken yüksek kontrastlı kenarları keskin tutar. Ancak çekirdek içeriğe bağlı olduğu için **ayrılabilir değildir** ve doğrudan hesaplama maliyeti $O(MNd^2)$'dir. Ayrıca **tuz-biber (impulse) gürültüsünde** aykırı piksel komşularından çok farklı yoğunluğa sahip olduğu için ağırlığı sıfıra yaklaşır ve gürültüyü temizleyemez (bunun için Median filtre gerekir).

### 14. $O(k^2)$ konvolüsyon ne zaman $O(2k)$'ye düşürülebilir? Örnekler ve istisnalar verin.
- **Cevap:** $K$ çekirdeği rank-1 ise, yani tek bir dikey ve yatay vektörün dış çarpımı olarak yazılabiliyorsa ($K = \mathbf{v}\mathbf{h}^T$, SVD'de yalnızca bir adet sıfır olmayan tekil değer), önce satırlara $\mathbf{h}^T$ ile, sonra sütunlara $\mathbf{v}$ ile 1B konvolüsyon uygulanarak maliyet piksel başına $k^2$'den $2k$'ye düşer. **Örnekler:** Box filtre, 2B Gaussian çekirdeği, Sobel ve Scharr operatörleri. **İstisnalar:** Çapraz çizgi/yönlü Gabor çekirdekleri (tam rank), Median filtre ve Bilateral filtre (doğrusal olmayan operatörler).

---

## Kategori 3: Öznitelikler, Homografi & Çoklu Görünüm Geometri (Soru 15–21)

### 15. Sobel ve Scharr operatörleri arasındaki fark nedir? Neden Canny kenar tespitinden önce Gauss bulanıklaştırma yapılır?
- **Cevap:** $3\times 3$ Sobel çekirdeği $[-1, 0, 1]$ türev ve $[1, 2, 1]^T$ yumuşatma kullanırken, **Scharr** $[-3, 0, 3]$ ve $[3, 10, 3]^T$ katsayılarıyla köşegen yönlerdeki gradyan açısı/büyüklüğü hatasını (rotational anisotropy) en aza indirir. Canny kenar dedektörü birinci türev aldığı için yüksek frekanslı gürültüyü de şiddetlendirir; öncesinde uygulanan Gauss filtresi gürültüyü bastırarak sahte kenar tepkilerini önler.

### 16. Harris köşe yanıtı $R = \det(M) - k(\operatorname{tr}(M))^2$ özdeğerler ($\lambda_1, \lambda_2$) cinsinden nasıl yorumlanır?
- **Cevap:** Yapı tensörü $M$'nin özdeğerleri iki ortogonal yöndeki yoğunluk değişim enerjisini verir ($\det(M) = \lambda_1\lambda_2$, $\operatorname{tr}(M) = \lambda_1 + \lambda_2$):
  - **Düz bölge:** $\lambda_1 \approx 0, \lambda_2 \approx 0 \implies |R|$ küçük.
  - **Kenar:** $\lambda_1 \gg \lambda_2 \approx 0 \implies \det(M) \approx 0$ ve $(\operatorname{tr}(M))^2$ büyük olduğu için $R < 0$.
  - **Köşe:** Hem $\lambda_1$ hem $\lambda_2$ büyük ve yakın ise $R \gg 0$ (tipik $k \in [0.04, 0.06]$).
  Harris dönme-değişmezdir ancak **ölçek-değişmez değildir**; ölçek değişince köşe kenara dönüşebilir.

### 17. ORB vs SIFT: Gerçek zamanlı gömülü sistemlerde neden ORB seçilir, hangi senaryolarda SIFT vazgeçilmezdir?
- **Cevap:** **ORB**, FAST köşe tespiti + yönlendirilmiş 256-bit ikili BRIEF tanımlayıcısı kullanır; tanımlayıcı eşleme CPU'da `POPCNT` komutuyla **Hamming mesafesi** üzerinden SIFT'in 128-boyutlu `float32` L2 mesafesinden 10–50× daha hızlıdır ve lisanssızdır. **SIFT** ise DoG (Difference of Gaussians) ölçek uzayı piramidi ve alt-piksel enterpolasyonu sayesinde **büyük ölçek farklarında (2×–4× zoom)**, afine/perspektif eğimlerde ve düşük kontrastlı dokularda çok daha yüksek eşleşme tekrarlanabilirliği (repeatability) sunar.

### 18. Lowe'un oran testi (`d1 < 0.75 * d2`) neden tek eşik değerinden daha güvenilirdir?
- **Cevap:** Görüntüde tekrarlayan dokular (pencere ızgarası, tuğla duvar) varsa bir tanımlayıcının doğru eşleşmeye olan mutlak mesafesi küçük olsa bile başka bir benzer yamaya olan mesafesi ($d_2$) de neredeyse aynıdır. Tek eşik ($d_1 < T$) bu belirsiz eşleşmeleri kabul eder ve RANSAC'ı zorlar. Lowe'un oran testi en yakın komşunun ikinci en yakın komşudan belirgin şekilde ($d_1 / d_2 < 0.75$) ayrışmasını şart koşarak tekrarlayan ve belirsiz eşleşmelerin büyük çoğunluğunu eler.

### 19. Homografi ($H$) ile Fundamental Matris ($F$) arasındaki temel geometrik fark nedir? Kaç nokta çifti gereklidir?
- **Cevap:** **Homografi ($H$)** $3\times 3$ (8 DoF) bir matristir ve yalnızca **düzlemsel bir sahne** veya **saf kamera dönmesi ($\mathbf{t}=\mathbf{0}$)** durumunda noktayı noktaya eşler ($\mathbf{p}' \sim H\mathbf{p}$); minimum **4 nokta çifti** (DLT ile her nokta 2 denklem) gerektirir. **Fundamental Matris ($F$)** ise genel 3B (düzlemsel olmayan) sahnelerde ve serbest kamera ötelemesinde ($\mathbf{t} \ne \mathbf{0}$) noktayı karşı görüntüdeki **epipolar doğruya** eşler ($\mathbf{p}'^T F \mathbf{p} = 0$, rank-2, 7 DoF); 8-nokta algoritması ile 8 (veya 7-nokta ile 7) nokta çifti gerektirir.

### 20. RANSAC iterasyon sayısı $N$, aykırı oran ($e$) ve örneklem büyüklüğü ($s$) ile nasıl değişir?
- **Cevap:** Bir iterasyonda seçilen $s$ noktanın tamamının doğru (inlier) olma olasılığı $(1-e)^s$'tir. En az $p$ (ör. $0.99$) olasılıkla en az bir temiz örneklem bulmak için gereken iterasyon sayısı:
  $$N = \frac{\log(1 - p)}{\log\bigl(1 - (1 - e)^s\bigr)}$$
  Örneklem büyüklüğü $s$ arttıkça (ör. Homografi için $s=4$ vs Fundamental matris için $s=8$) ve aykırı oran $e$ büyüdükçe $N$ üstel olarak büyür (ör. $e=0.5, s=8 \implies N \approx 1177$; $s=4 \implies N \approx 72$). Bu yüzden RANSAC öncesi Lowe oranı gibi ön filtrelemeler $e$'yi düşürerek hızı katlar.

### 21. Stereo görüşte derinlik çözünürlüğü ($\Delta Z$) taban mesafesi ($B$), odak ($f$) ve derinlik ($Z$) ile nasıl değişir?
- **Cevap:** Stereo üçgenleme denklemi $Z = \frac{f B}{d}$'dir. Eşitsizlikteki $\Delta d$ piksel ölçüm hatasına göre türev alındığında derinlik hatası:
  $$\Delta Z \approx \frac{Z^2}{f B} \Delta d$$
  Derinlik hatası mesafenin **karesiyle ($Z^2$)** büyür! Uzak mesafelerde doğruluğu artırmak için $f$ veya taban mesafesi $B$ büyütülmeli ya da alt-piksel eşitsizlik kestirimiyle $\Delta d$ küçültülmelidir. Öte yandan çok büyük $B$, yakın mesafelerde örtüşme (occlusion) ve ortak görüş alanı kaybına yol açar.

---

## Kategori 4: Morfoloji, Segmentasyon & Takip (Soru 22–28)

### 22. Morfolojik Opening ve Closing operasyonları sırasıyla hangi gürültü ve kusurları temizler? Sıra neden önemlidir?
- **Cevap:** **Opening ($A \circ B = (A \ominus B) \oplus B$)** önce aşındırma ile yapısal elemandan küçük izole beyaz gürültü beneklerini ve ince köprüleri yok eder, ardından kalan nesneleri eski boyutuna geri genişletir. **Closing ($A \bullet B = (A \oplus B) \ominus B$)** önce genişleme ile nesne içindeki küçük siyah delikleri ve dar kopuklukları kapatır, sonra dış sınırı eski boyutuna daraltır. Operasyonlar değişmeli değildir (non-commutative) ve her ikisi de idempotenttir ($((A \circ B) \circ B) = A \circ B$).

### 23. Düzensiz aydınlatma altındaki bir belgede Otsu eşikleme neden başarısız olur? Adaptive ve Niblack nasıl çözer?
- **Cevap:** Otsu tüm görüntü histogramını iki sınıfa (bimodal) bölen tek bir küresel eşik seçer. Gölge veya gradyanlı aydınlatmada karanlık taraftaki arka plan, aydınlık taraftaki koyu metinden daha düşük yoğunlukta olabilir; tek eşik bir tarafı tamamen siyah diğer tarafı tamamen beyaz yapar. **Adaptive thresholding** eşiği $b\times b$ yerel komşuluk ortalamasından hesaplar ($T(x,y)=\mu(x,y)-C$). **Niblack** ise yerel standart sapmayı da dahil ederek ($T(x,y) = \mu(x,y) + k\sigma(x,y)$) düşük kontrastlı ve gürültülü bölgelerde metin sınırlarını daha hassas yakalar.

### 24. Birbirine temas eden madeni paraları ayırmak için Watershed boru hattında neden doğrudan ikili görüntü değil Mesafe Dönüşümü (Distance Transform) kullanılır?
- **Cevap:** İkili görüntüde iki temas eden daire tek bir bağlı bileşen oluşturur; kontur bulucu bunları tek nesne sayar. **Öklid Mesafe Dönüşümü (`cv2.distanceTransform`)** her ön plan pikselinin kenara uzaklığını hesaplayarak her paranın merkezinde belirgin bir yerel tepe noktası üretir. Bu tepeler eşiklendiğinde birbirinden ayrık **kesin ön plan (sure foreground)** tohumları elde edilir; belirsiz sınır bölgesi Watershed havzası olarak işaretlenir ve su yükselirken tam temas çizgisinde baraj (sınır `-1`) örülür.

### 25. GrabCut algoritması graf kesimi (min-cut) ve GMM'yi nasıl birleştirir?
- **Cevap:** GrabCut, başlangıç dikdörtgeni veya kullanıcı fırça darbelerinden ön plan ve arka plan renk dağılımlarını birer **Gauss Karışım Modeli (GMM)** ile modeller. Piksel düğümlerini arka plan (sink) ve ön plan (source) terminallerine bağlayan bir graf kurar: terminal kenar ağırlıkları GMM olasılıklarından (data term), komşu piksel kenar ağırlıkları ise renk benzerliğinden (smoothness term) gelir. **Min-cut / Max-flow** ile en düşük maliyetli kesim bulunur, yeni etiketlerle GMM parametreleri güncellenir ve yakınsayana kadar iteratif olarak tekrarlanır.

### 26. Lucas-Kanade seyrek optik akış hangi üç temel varsayıma dayanır ve "Açıklık Problemi" (Aperture Problem) nedir?
- **Cevap:** Üç varsayım: (1) **Parlaklık sabitliği** ($I(x+u,y+v,t+1)=I(x,y,t)$), (2) **Küçük hareket** (1. mertebe Taylor açılımının geçerli olması için $\le 1\text{ px}$; piramit kullanımıyla aşılır), (3) **Uzamsal tutarlılık** (küçük $w\times w$ penceredeki tüm pikseller aynı $(u,v)$ ile hareket eder). Tek bir kenar üzerinde gradyan yalnızca kenara dik yönde sıfırdan farklıysa $A^T A$ yapı tensörü tekil olur ve yalnızca kenara dik akış bileşeni çözülebilir; teğet hareket belirsiz kalır (**Aperture Problem**). Bu yüzden Lucas-Kanade sadece iyi köşe noktalarında (Shi-Tomasi / Harris) kararlıdır.

### 27. Farneback yoğun optik akış ile Lucas-Kanade ne zaman tercih edilmelidir?
- **Cevap:** **Lucas-Kanade** yalnızca seçilmiş köşe noktalarında çalıştığı için çok hızlıdır; SLAM, görsel odometri ve seyrek nokta takibi için idealdir. **Farneback** komşulukları kuadratik polinomlarla yakınsayarak tüm piksel ızgarasında yoğun $(u,v)$ vektör alanı üretir; deforme olan yüzeyler, sıvı/kalabalık hareketi veya yoğun hareket segmentasyonu gerektiğinde tercih edilir, ancak hesaplama maliyeti belirgin biçimde yüksektir.

### 28. Kalman filtresinde süreç gürültüsü ($Q$) ile ölçüm gürültüsü ($R$) oranının ($Q/R$) takip davranışına etkisi nedir?
- **Cevap:** Kalman kazancı $K_k = P_{k|k-1}H^T(HP_{k|k-1}H^T + R)^{-1}$, tahmin ile ölçüm arasındaki güven dengesini kurar.
  - **$Q$ yüksek / $R$ düşük:** Sistem modeline az, yeni ölçüme çok güvenilir; $K_k$ büyür, filtre ani manevralara hızlı tepki verir ancak ölçüm gürültüsünü (jitter) geçirir.
  - **$Q$ düşük / $R$ yüksek:** Hareket modeline çok güvenilir; $K_k$ küçülür, yörünge çok pürüzsüz olur ama ani yön değişimlerinde gecikme (lag) ve model sapması oluşur.

---

## Kategori 5: Derin Öğrenme, NMS & Kalite Metrikleri (Soru 29–35)

### 29. Haar + Cascade vs HOG + SVM vs Modern CNN/YOLO: Doğruluk, hız ve veri ihtiyacı açısından karşılaştırın.
- **Cevap:** **Haar Cascade** integral görüntü ile CPU'da milisaniye altı hızda çalışır ancak dikdörtgen kontrast öznitelikleri döndürme ve örtüşmeye karşı kırılgandır. **HOG + SVM** kenar yönelim histogramlarıyla aydınlanma değişimlerine daha gürbüzdür ve orta düzey CPU maliyetiyle yaya tespitinde iyi çalışır ancak çok ölçekli pencere taraması yavaştır. **CNN / YOLO** uçtan uca hiyerarşik öznitelikler öğrenerek karmaşık sahnelerde açık ara en yüksek mAP değerine ulaşır; buna karşılık büyük etiketli veri seti ve GPU/NPU hızlandırma gerektirir.

### 30. YOLO gibi tek aşamalı dedektörlere girdi verirken neden basit `resize` yerine `letterbox_image` (en-boy koruyan dolgu) kullanılır?
- **Cevap:** En-boy oranını bozan doğrudan `resize` ($1920\times 1080 \to 640\times 640$) nesnelerin geometrik oranlarını ezer (ör. daireler elipse, yayalar ince şeritlere dönüşür). Bu durum hem eğitim dağılımıyla uyumsuzluk yaratıp mAP'ı düşürür hem de kutu koordinatlarının geri ölçeklenmesinde orantısız hata üretir. **Letterbox** en-boy oranını koruyarak ölçekler ve kalan boşlukları sabit gri (`114`) ile doldurur; çıktı kutularından dolgu ofseti çıkarılıp tek bir ölçek faktörüyle orijinal çözünürlüğe hatasız dönülür.

### 31. Standart Greedy NMS (Non-Maximum Suppression) algoritmasının zaman karmaşıklığı ve kalabalık sahnelerdeki zayıf noktası nedir?
- **Cevap:** $N$ kutu skoruna göre sıralanır ($O(N\log N)$) ve ikili IoU karşılaştırması en kötü durumda $O(N^2)$ sürer. Zayıf noktası: iki farklı nesne yan yana durup yüksek IoU ile örtüştüğünde (ör. kalabalıktaki iki yaya) düşük skorlu kutu tamamen silinir ve **Recall düşer**. Çözümler: skoru tamamen sıfırlamak yerine IoU ile orantılı azaltan **Soft-NMS** veya merkez mesafesi + en-boy oranı kullanan **DIoU-NMS**.

### 32. IoU, GIoU ve CIoU arasındaki fark nedir? Neden modern dedektörler regresyon kaybında IoU yerine CIoU kullanır?
- **Cevap:** Standart $\text{IoU} = \frac{|A \cap B|}{|A \cup B|}$, iki kutu hiç kesişmediğinde sıfır olur ve gradyanı kaybolur (vanishing gradient). **GIoU** en küçük kapsayan kutunun ($C$) boş alanını cezalandırarak kesişmeyen kutulara da gradyan sağlar. **CIoU (Complete IoU)** buna ek olarak kutu merkezleri arası normalize Öklid mesafesini ve en-boy oranı tutarlılığını ($v, \alpha$) da minimize ederek kutu hizalamasının çok daha hızlı ve hassas yakınsamasını sağlar.

### 33. `mAP@0.5` ile `mAP@0.5:0.95` arasındaki fark nedir? Neden ikisi birlikte raporlanır?
- **Cevap:** `mAP@0.5`, tahmin kutusuyla gerçek kutunun (GT) örtüşmesi $\text{IoU} \ge 0.50$ olduğunda doğru kabul eder; bu metrik dedektörün "nesneyi kabaca bulma" başarısını ölçer. `mAP@0.5:0.95` (COCO standardı) ise IoU eşiğini $0.50$'den $0.95$'e $0.05$ adımlarla (10 eşik) tarayıp ortalamasını alır; sıkı sınır hizalaması (localization precision) olmadan yüksek puan almak imkânsızdır. İkisi birlikte hem tespit kapsamını hem kutu hassasiyetini gösterir.

### 34. Sınıf dengesizliği olan bir nesne tespit veri setinde Accuracy neden yanıltıcıdır? Precision-Recall dengesi nasıl ayarlanır?
- **Cevap:** Bir sahnede 1 milyon arka plan aday penceresine karşılık 3 gerçek nesne varsa her şeye "arka plan" diyen bir model %99.999 accuracy alır ama hiçbir nesneyi bulamaz. **Precision** ($\frac{\text{TP}}{\text{TP}+\text{FP}}$) yanlış alarmları, **Recall** ($\frac{\text{TP}}{\text{TP}+\text{FN}}$) kaçırılan nesneleri ölçer. Güven skoru eşiği (confidence threshold) yükseltilirse Precision artar, Recall düşer; eşik düşürülürse Recall artar, Precision düşer. Endüstriyel hata tespitinde genelde yüksek Recall istenirken, otonom frenlemede yüksek Precision kritiktir.

### 35. Görüntü kalitesini ölçerken PSNR neden insan algısıyla her zaman örtüşmez ve SSIM nasıl fark yaratır?
- **Cevap:** $\text{PSNR} = 10\log_{10}(255^2 / \text{MSE})$ yalnızca piksel bazlı karesel farkı ölçer; görüntüyü 1 piksel yana kaydırmak, hafif kontrast değiştirmek veya yüksek frekanslı dokuyu bulanıklaştırmak algısal kaliteyi farklı etkilese de MSE'yi çok bozabilir ya da tersine yapay olarak düşük tutabilir. **SSIM** yerel pencerelerde parlaklık ($l$), kontrast ($c$) ve yapısal korelasyonu ($s$) ayrı çarpanlarla değerlendirerek insan gözünün yapısal bozulmalara (bloklanma, bulanıklık) olan duyarlılığını çok daha doğru yansıtır.

---

## Kategori 6: Üretim Mühendisliği, Performans & Gerçek Zamanlı Sistemler (Soru 36–42)

### 36. Windows'ta Türkçe veya Unicode dosya yollarında `cv2.imread` / `cv2.imwrite` neden başarısız olur ve doğru çözüm nedir?
- **Cevap:** OpenCV'nin Windows üzerindeki standart C++ dosya I/O katmanı (`fopen`) yerel ANSI kod sayfasını (ör. CP1254 veya CP1252) kullanır; UTF-8 kodlanmış Python dizelerindeki `ğ`, `ş`, `ı`, `İ`, `ö`, `ç` gibi karakterleri çözemez ve sessizce `None` döndürür (veya yazma hatası verir). Doğru ve taşınabilir çözüm: okumada `np.fromfile(path, dtype=np.uint8)` + `cv2.imdecode(buf, flags)`, yazmada `cv2.imencode(ext, image)` + `encoded.tofile(path)` (veya `Path.write_bytes`) kullanmaktır.

### 37. 60 FPS (16.6 ms/kare bütçe) çalışan bir gerçek zamanlı boru hattında gecikmeyi (latency) ve FPS'i düşüren başlıca darboğazlar nelerdir?
- **Cevap:** (1) Her karede büyük `float64` bellek kopyaları/ayırmaları (allocation churn), (2) Python iç içe `for` döngüleri (NumPy vektörleştirme veya C++/OpenCV yerine), (3) Senkron disk I/O veya gereksiz renk uzayı dönüşümleri (`BGR↔RGB↔GRAY`), (4) GPU→CPU senkron kopyalamaları (`cudaMemcpy` darboğazı), (5) Büyük çekirdekli ayrılabilir olmayan filtreler (örn. büyük `d` ile Bilateral). Çözüm: ön-ayrılmış tamponlar (pre-allocated buffers), Producer-Consumer kuyrukları ile asenkron yakalama/işleme, ROI kırpma ve INT8/FP16 çıkarım.

### 38. Çok kanallı (multi-threaded) kamera yakalama + çıkarım mimarisinde kuyruk birikmesi (frame lag) nasıl önlenir?
- **Cevap:** Üretici (kamera thread) tüketici (model çıkarımı) hızından yüksekse sınırsız bir FIFO kuyruğu saniyeler içinde bellek şişmesine ve artan gecikmeye (stale frames) yol açar. Gerçek zamanlı sistemlerde **boyutu 1 veya 2 olan düşürmeli (drop-oldest / ring buffer)** kuyruk kullanılmalıdır; tüketici hazır olduğunda her zaman **en güncel kareyi** alır ve eski kareler atılır.

### 39. ONNX/TensorRT dağıtımında FP32, FP16 ve INT8 nicemlemenin (quantization) doğruluk ve hız ödünleşimi nasıldır?
- **Cevap:** **FP32** tam hassasiyet sunar ama bellek bant genişliği ve FLOPs açısından en yavaştır. **FP16** bellek kullanımını yarıya indirir, Tensor Core/NPU üzerinde tipik 2–3× hızlanma sağlar ve CV modellerinde doğruluk kaybı neredeyse sıfırdır (<0.1% mAP). **INT8** 4× bellek küçültme ve 3–4× hızlanma verir; ancak aktivasyon aralıklarını ayarlamak için **temsili bir kalibrasyon veri seti** (PTQ) veya Quantization-Aware Training (QAT) gerektirir, aksi halde küçük nesne veya regresyon hassasiyetinde belirgin düşüş yaşanabilir.

### 40. 8×8 blok DCT (JPEG) sıkıştırmasında kalite faktörü ($Q=20$ vs $Q=85$) nasıl çalışır ve bloklanma artefaktı neden oluşur?
- **Cevap:** Görüntü $8\times 8$ bloklara bölünür, `cv2.dct` ile uzamsal yoğunluklar frekans katsayılarına çevrilir ve insan gözünün düşük duyarlılığa sahip olduğu yüksek frekans katsayıları kuantalama matrisindeki daha büyük değerlere bölünüp yuvarlanır. $Q$ küçüldükçe ($Q=20$) kuantalama adımları büyür, yüksek frekansların neredeyse tamamı sıfırlanır (yüksek sıkıştırma, düşük dosya boyutu), ancak her $8\times 8$ blok bağımsız kuantalandığı için blok sınırlarında süreksizlik (**blocking artifact**) ve keskin kenarlarda **mosquito noise** oluşur.

### 41. Kamera boru hattında deterministik test ve benchmark tasarımı nasıl olmalıdır?
- **Cevap:** Dış dosya veya canlı kamera donanımına bağımlılığı kaldırmak için sabit tohumlu (`np.random.default_rng(seed)`) sentetik sahneler kullanılmalıdır. Benchmarklarda ilk çağrı JIT/önbellek/OpenCV thread havuzu başlatma maliyetini içerdiğinden mutlaka **ısınma (warmup)** turları atılmalı, ardından çoklu tekrarın **medyan** süresi (`time.perf_counter()`) raporlanmalıdır (ortalama, OS zamanlayıcı sıçramalarından etkilenir). CI ortamlarında `MPLBACKEND=Agg` ile başsız (headless) çalışma güvenceye alınmalıdır.

### 42. Üretimde model veya kamera drift'ini (ortam değişimi, lens kirlenmesi, odak kayması) otomatik olarak nasıl izlersiniz?
- **Cevap:** Üretim hattında her karede veya örnekleme aralığında hafif telemetri metrikleri izlenir: (1) **Netlik metriği** (Laplacian varyansı $\operatorname{Var}(\nabla^2 I)$ düşüşü lens kirlenmesi veya odak kaymasını yakalar), (2) **Pozlama ve doygunluk** (piksel histogramında $\%0$ veya $\%255$ yığılması aşırı/yetersiz pozlamayı gösterir), (3) **Tespit istatistikleri** (ortalama güven skoru dağılımı, kare başına tespit sayısı ve boş kare oranındaki ani kaymalar). Bu göstergeler eşikleri aştığında otomatik yeniden kalibrasyon veya uyarı tetiklenir.
