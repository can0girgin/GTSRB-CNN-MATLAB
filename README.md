# GTSRB · MATLAB ile trafik levhası sınıflandırma

43 trafik levhası sınıfı için sıfırdan yazılmış bir CNN. MATLAB R2026b üzerinde CPU ile test edildi. Deep Learning Toolbox gerekmez. Eğitilmiş model [results/full/model.mat](results/full/model.mat) içinde. Veri setini ayrıca indirebilirsin.

## Hızlı başlangıç

GitHub'da **Code → Download ZIP** seçip proje ZIP'ini çıkar. MATLAB'da **Current Folder** olarak `BASLA.m` ve `+cnn` klasörünün birlikte bulunduğu dizini seç.

- **Kendi fotoğrafınla:** `BASLA.m` dosyasını açıp **Run**'a bas. GTSRB yoksa dosya seçici açılır. Tek levhaya kırpılmış bir PNG veya JPEG seç. En olası üç sınıfı görürsün.
- **Veri indirmeden kodu denemek için:** Komut penceresinde `test_cnn` ve ardından `ders_1` çalıştır.
- **Test fotoğrafları, ders 2–3 ve eğitim için:** Aşağıdaki adımlarla veriyi yerleştir.

## GTSRB veri setini yerleştirme

1. [Kaggle'da GTSRB sayfasını aç](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) ve **Download** ile veri setinin tamamını indir.
2. İndirdiğin arşivin adını `GTSRB.zip` yap. Projenin içindeki `data` klasörüne ZIP'i açmadan koy. Dosya yolu tam olarak `data/GTSRB.zip` olmalı.
3. MATLAB'da `BASLA` çalıştır. İlk açılışta MATLAB arşivi `data/raw/` altına çıkarır ve test görüntülerini hazırlar. İlk eğitimde eğitim görüntülerini de işler. Sonraki çalıştırmalarda hazır MAT dosyalarını okur.

```text
GTSRB-CNN-MATLAB/
├── BASLA.m
├── +cnn/
├── results/full/model.mat
└── data/
    └── GTSRB.zip
```

**Arşivi kendin açtıysan** `Train.csv`, `Test.csv`, `Train/` ve `Test/` doğrudan `data/` altında yan yana olmalı. Örneğin `data/Train.csv` doğru konumdur. `data/archive/Train.csv` için dosyaları bir üst dizine taşı. Farklı bir arşive geçersen eski önbellekleri ve `data/raw/` dizinini önce başka yere taşı.

## Test sonuçları

Hazır model 12.630 test görüntüsünden 11.082'sini doğru sınıflandırdı. Doğruluk **%87,74**, makro F1 **0,8261**. Sekiz tur arasından en düşük doğrulama kaybına sahip ikinci tur seçildi.

![Eğitim ve doğrulama eğrileri](results/full/learning.png)

## Kodu okuyarak öğren

Her dersin ilk bölümünden başla. Ctrl+Enter ile bir bölüm çalıştır, Workspace'teki değişkenlere bak ve sonraki bölüme geç.

1. **ders_1.m** — Küçük matriste ilk sonuç 20. K(1,1) değerini 1'den 2'ye çıkarırsan ilk sonuç kaç olur? Denemeden önce tahmin et. Sabit sonuçları kontrol eden assert satırları için örneği eski haline döndür.
2. **ders_2.m** — Dur levhasında 3×3 pencere seç. Üç renk kanalının katkısını toplayıp bias eklediğinde ağdaki aynı konumun değerini bulacaksın. f değerini değiştirince harita nasıl değişiyor?
3. **ders_3.m** — Yeni bir ağ sekiz görüntüyü tekrar tekrar görüyor. İlk filtredeki sayıları önce ve sonra karşılaştır. Bu küçük deneyde kaybın düşmesi, aynı örnekleri öğrenebildiğini gösterir.

## Bir görüntüye ne oluyor?

| İşlem | Tek fotoğraf için çıkış | Kod |
|---|---|---|
| Her görüntüyü kendi ortalaması ve ölçeğiyle normalize et | 32×32×3 | +cnn/normalize.m |
| 16 filtre, ReLU, 2×2 max pooling | 16×16×16 | +cnn/forward.m |
| 32 filtre, ReLU, 2×2 max pooling | 8×8×32 | +cnn/forward.m |
| Tek sütuna diz, W ile çarp ve bias ekle | 2048 özellik → 43 skor | +cnn/forward.m |
| Softmax ve çapraz entropi | 43 olasılık ve bir kayıp | +cnn/loss.m |

Her filtre 3×3 ve tüm giriş kanallarını kapsıyor. Kenarlara bir sıra sıfır ekleyip birer piksel ilerliyoruz. Filtreyi çevirmeden yapılan bu işlem çapraz korelasyondur. ReLU negatif değerleri sıfırlar. Pooling her 2×2 bölgenin en büyük değerini tutar.

**Eğitim döngüsünü** train_gtsrb.m içinde batch satırından itibaren oku. forward skorları bulur. loss doğru sınıfa verilen olasılık p için −ln(p) hesaplar ve gruptaki kayıpların ortalamasını alır. backward zincir kuralıyla her ağırlığın türevini hesaplar. adam bu türevlerle ağırlıkları günceller. test_cnn fonksiyonu seçilen türevleri, ağırlığı çok az artırıp azaltarak elde edilen sayısal türevlerle karşılaştırır.

## Komutlar

MATLAB'da Current Folder olarak CNN klasörünü seç. Komutları ayrı ayrı çalıştır.

```matlab
predict_sign(17)                     % Test listesinin 17. fotoğrafı
predict_sign('levha.png')            % Kırpılmış tek levha, dosya yolunu ver
test_cnn                             % Katman ve türev kontrolleri
train_gtsrb('demo',3)                % Hızlı deneme, results/demo içine yazar
predict_sign(1,'demo')               % Küçük ağın tahmini
train_gtsrb('full',8)                % results/full modelini ve geçmişini yeniler
result = evaluate_gtsrb('full');     % Test raporunu ve grafikleri yeniler
```

Yeniden eğitimden sonra aynı modda değerlendirmeyi de çalıştır. Eğitim ilk 64 görüntüden sonra ağırlıkları günceller ve bu şekilde devam eder. Son grup daha küçük olabilir. Bir epoch, tüm eğitim görüntülerinin bir kez görülmesidir. Eğitim doğruluğu bu tur içindeki tahminlerden, doğrulama doğruluğu turun sonundaki sabit ağdan hesaplanır.

## Sonuçları okuma

GTSRB'nin 39.209 eğitim görüntüsünden 31.380'i öğrenme, 7.829'u doğrulama için ayrıldı. Aynı levhanın ardışık kareleri tek grupta tutuldu. En düşük doğrulama kaybına sahip tur seçildi. 12.630 ayrı test görüntüsünün etiketleri yalnızca değerlendirmede ve ders örneğinde kullanıldı.

- **results/full/metrics.csv** seçilen turu, doğruluğu ve sınıfların F1 değerlerinin eşit ağırlıklı ortalamasını gösterir.
- **learning.png** eğitim ve doğrulama eğrilerini gösterir. İki kayıp birbirinden uzaklaşınca ağın örnekleri ezberleyip ezberlemediğini tartış.
- **confusion.csv** satırları gerçek, sütunları tahmin edilen sınıflardır. **confusion.png** satır başına oranları, **classes.csv** sınıf bazında ölçümleri gösterir. predictions.csv ve examples.png dosyalarını evaluate_gtsrb üretir.

Model tek levha içeren bir görüntüyü 43 sınıftan birine atar. Tüm sokak fotoğrafında levhanın konumunu aramaz. Softmax değeri modelin sınıfa verdiği ağırlıktır. Yanlış bir tahminde de yüksek çıkabilir.

## Veri

[Kaggle GTSRB](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) · [German Traffic Sign Recognition Benchmark](https://benchmark.ini.rub.de/gtsrb_dataset.html)

J. Stallkamp, M. Schlipsing, J. Salmen ve C. Igel, The German Traffic Sign Recognition Benchmark, IJCNN 2011. Görüntüler 32×32 RGB biçimine dönüştürülür. Etiketler 0–42, MATLAB indisleri 1–43 arasındadır.
