# Credit Card Fraud Detection — EDA Raporu

## 1. Veri Seti Özeti

Bu proje, Kaggle'ın **Credit Card Fraud Detection** veri seti üzerinde yapılmış bir Keşifsel Veri Analizi (EDA) çalışmasıdır. Veri seti, gerçek bir bankanın 2 günlük (~48 saat) kredi kartı işlem kayıtlarından oluşmaktadır.

- **Satır sayısı:** 284.807 işlem (temizlik sonrası 283.726)
- **Sütun sayısı:** 31
  - `Time`: İlk işlemden itibaren geçen saniye
  - `V1`–`V28`: Gizlilik gereği PCA (Principal Component Analysis) ile anonimleştirilmiş, orijinal anlamı bilinmeyen 28 sayısal bileşen
  - `Amount`: İşlem tutarı
  - `Class`: Hedef değişken (0 = normal işlem, 1 = dolandırıcılık/fraud)
- **Eksik değer:** Yok
- **Problem tipi:** İkili sınıflandırma (binary classification)

---

## 2. Veri Temizliği

Veri setinde **1.081 tekrar eden (duplicate) satır** tespit edildi. Sürekli (float) değişkenlerden oluşan 30 sütunun birebir aynı değerlerle tesadüfen tekrar etmesi istatistiksel olarak ihmal edilebilir bir olasılık taşıdığından, bu satırların veri toplama/loglama sürecinden kaynaklanan gerçek tekrarlar olduğu değerlendirilmiş ve silinmiştir.

| | Silme Öncesi | Silme Sonrası | Silinen |
|---|---|---|---|
| Normal (Class=0) | 284.315 | 283.253 | 1.062 |
| Fraud (Class=1) | 492 | 473 | 19 |
| **Toplam** | **284.807** | **283.726** | **1.081** |

Fraud sınıfından 19 satırın (mevcut fraud örneklerinin ~%3,9'u) silinmiş olması not edilmelidir — zaten az sayıda olan pozitif sınıf örnekleri bu işlemle bir miktar daha azalmıştır. Bu, ileride model performansı değerlendirilirken akılda tutulması gereken bir detaydır.

---

## 3. Class Imbalance (Sınıf Dengesizliği)

Veri setindeki en belirleyici özellik, hedef değişkenin aşırı dengesiz dağılımıdır:

| Class | Sayı | Oran |
|---|---|---|
| Normal (0) | 283.253 | %99,83 |
| Fraud (1) | 473 | %0,17 |

Bu oran, standart bir bar grafiğinde neredeyse görünmeyecek kadar ekstrem olduğundan, görselleştirmede logaritmik ölçek (log scale) kullanılmıştır.

**Neden önemli:** Bu düzeyde bir dengesizlik, modelleme aşamasında ciddi sonuçlar doğurur:
- **Accuracy** metriği yanıltıcı olur (tüm işlemleri "normal" tahmin eden bir model bile %99,8 accuracy elde eder, ama fraud'u hiç yakalayamaz)
- Bunun yerine **precision, recall, F1-score, ROC-AUC / PR-AUC** gibi metriklere odaklanmak gerekir
- Model eğitiminde **class_weight ayarlama, undersampling, oversampling (SMOTE)** gibi tekniklerin değerlendirilmesi gerekecektir — ancak bu adımlar EDA'nın değil, modelleme aşamasının kapsamındadır

---

## 4. Amount ve Time Analizi

### Amount (İşlem Tutarı)
- Ham dağılım belirgin şekilde **sağa çarpık (right-skewed)**: işlemlerin büyük çoğunluğu düşük tutarlı, az sayıda yüksek tutarlı işlem uzun bir kuyruk oluşturuyor (genel medyan: 22,00, genel ortalama: 88,47 — ortalamanın medyandan belirgin yüksek olması çarpıklığın göstergesi).
- `log1p` dönüşümü uygulandığında dağılım normale yaklaşıyor — bu, ileride kurulacak modellerde `Amount` yerine `Amount_log`'un daha kullanışlı bir özellik olabileceğine işaret ediyor.
- Class'a göre kırılımda net bir fark görülüyor:

| | Normal (0) | Fraud (1) |
|---|---|---|
| Ortalama | 88,41 | 123,87 |
| Medyan | 22,00 | 9,82 |
| Std | 250,38 | 260,21 |
| Max | 25.691,16 | 2.125,87 |

  Fraud işlemlerin **medyanı** normal işlemlerden düşük (9,82 vs 22,00) — yani tipik bir fraud işlemi küçük tutarlı. Ama **ortalaması** normalden yüksek (123,87 vs 88,41), bu da fraud grubunda birkaç nispeten büyük tutarlı işlemin ortalamayı yukarı çektiğini gösteriyor. İlginç bir detay: en büyük fraud işlemi (2.125,87) en büyük normal işlemden (25.691,16) çok daha küçük — yani aşırı yüksek tutarlı işlemler fraud değil, normal işlemler arasında görülüyor.

### Time / Hour (İşlem Saati)
- `Time` sütunu saniye cinsinden olduğundan, `(Time // 3600) % 24` işlemiyle **günün saatine** (0-23) dönüştürülmüştür.
- Günlük işlem yoğunluğunda beklenen insan davranışı örüntüsü gözlemlenmiştir: gece saatlerinde işlem hacmi düşerken, gündüz saatlerinde artmaktadır.
- Fraud ve Normal işlemlerin saatlik dağılımları karşılaştırıldığında (density-normalize edilmiş histogram), aralarında dağılım şekli farklılıkları gözlemlenmiştir.

---

## 5. V1–V28 (PCA Bileşenleri) Analizi

### Neden Anonim?
V1–V28, orijinal işlem özelliklerinin (muhtemelen konum, harcama kategorisi, davranış paterni gibi hassas veriler) PCA ile dönüştürülmüş halidir. Bu sayede veri gizliliği korunurken sayısal analiz imkânı sunulmuştur. Bileşenlerin gerçek dünya karşılığı bilinmediğinden, bunlar üzerinde doğrudan yorum yapılamaz — yalnızca istatistiksel örüntüler incelenebilir.

### Temel İstatistikler
Tüm V değişkenleri ortalaması ~0, standart sapması ~1'e yakın çıkmıştır — bu, PCA'nın standardize edilmiş çıktı üretmesinin doğal bir sonucudur.

### Korelasyon Matrisi
V1–V28 arasındaki korelasyon matrisi incelendiğinde, köşegen dışı tüm değerlerin neredeyse tamamen sıfıra yakın olduğu görülmüştür. Bu sonuç, PCA'nın matematiksel tanımı gereği ürettiği bileşenlerin **ortogonal (birbirinden bağımsız)** olması gerektiği teorik beklentisiyle tam olarak örtüşmektedir.

### Fraud'u Ayırt Eden Bileşenler
Her V değişkeninin `Class` ile korelasyonu hesaplanmış ve mutlak değere göre sıralanmıştır. En güçlü ilişkiye sahip 10 değişken:

| Değişken | \|Korelasyon\| |
|---|---|
| V17 | 0,3135 |
| V14 | 0,2934 |
| V12 | 0,2507 |
| V10 | 0,2070 |
| V16 | 0,1872 |
| V3 | 0,1823 |
| V7 | 0,1723 |
| V11 | 0,1491 |
| V4 | 0,1293 |
| V18 | 0,1053 |

En yüksek korelasyona sahip 6 değişken (**V17, V14, V12, V10, V16, V3**) için Class'a göre boxplot karşılaştırması yapılmış; bu değişkenlerin Fraud ve Normal işlemler arasında görsel olarak belirgin dağılım farklılıkları taşıdığı gözlemlenmiştir. Bu bulgular, söz konusu bileşenlerin ileride kurulacak bir sınıflandırma modelinde güçlü öngörücü (predictive) özellikler olabileceğine işaret etmektedir.

---

## 6. Sonuç ve Sonraki Adımlar

Bu EDA çalışması, Credit Card Fraud Detection veri setinin temel yapısını, veri kalitesi sorunlarını (duplicate kayıtlar) ve fraud tespiti açısından anlamlı sinyaller taşıyan değişkenleri ortaya koymuştur. Öne çıkan bulgular:

1. Veri seti aşırı dengesiz (%99,83 vs %0,17) — modelleme aşamasında özel dikkat gerektirir
2. `Amount` ve saatlik işlem yoğunluğu, fraud/normal ayrımında kısmi sinyal taşımaktadır
3. V1–V28 arasında **V17, V14, V12, V10, V16, V3** fraud ayrımında en güçlü bileşenler olarak öne çıkmaktadır
4. PCA bileşenlerinin ortogonal yapısı veri üzerinde doğrulanmıştır

**Sonraki adımlar (bu projenin kapsamı dışında, ileriki bir modelleme projesi için):**
- Class imbalance'ı ele almak için class_weight / SMOTE gibi tekniklerin değerlendirilmesi
- Öne çıkan değişkenler (V17, V14, V12, V10, V16, V3 + Amount_log + Hour) ile bir baseline sınıflandırma modeli (Logistic Regression, Random Forest vb.) kurulması
- Model değerlendirmesinde accuracy yerine precision/recall/F1/PR-AUC odaklı bir yaklaşım benimsenmesi

---

## Kullanılan Araçlar
Python, Pandas, NumPy, Matplotlib, Seaborn
