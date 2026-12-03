# Deepfake ses tespitinde yöntem ve deney sonuçları

Bu bitirme projesinde doğal ve sentetik konuşmayı ayırt etmek için dört
sınıflandırıcı karşılaştırıldı. ASVspoof 2019 LA üzerinde eğitilen modeller
hem 2019 LA hem de 2021 LA değerlendirme kümelerinde test edildi. Fake-or-Real
veri kümesi için ayrı modeller eğitildi.

## Ses özellikleri

Ses kayıtları gerektiğinde 16 kHz'e yeniden örneklendi. Önceden eğitilmiş
WavLM Large ve XLS-R 300M modellerinin 6. ve 10. katmanlarından dört özellik
dizisi çıkarıldı. Her dizi 1024 boyutlu karelerden oluşur. ASVspoof
sınıflandırıcılarında dizi uzunluğu 200 kareye sabitlenir. Kısa diziler
sıfırlarla doldurulur, uzun diziler ise kırpılır.

## Sınıflandırıcılar

Dört model de her özellik dizisini önce zaman ekseninde özetler. T-ASP adı
verilen bu adım, karelerin dikkat ağırlıklarına göre ortalama ve standart
sapma hesaplar. L-ASP aynı işlemi dört kanalın özetleri üzerinde uygular ve
sınıflandırıcıya 4096 boyutlu bir temsil verir.

- Referans model, bu temsilden iki sınıf skoru üretir ve çapraz entropiyle eğitilir. [Model kodu](../experiments/asvspoof2019_la/baseline/fusion_model.py)
- OC-Softmax modeli, temsili 256 boyuta indirger. Öğrenilen bir merkezle benzerlik üzerinden gerçek ve sahte örnekleri ayırır. [Model kodu](../experiments/asvspoof2019_la/ocsoftmax/fusion_model.py)
- Transformer, T-ASP ile L-ASP arasına tek katmanlı ve sekiz başlı bir dikkat bloğu ekler. Çıkışta OC-Softmax kullanılır. [Model kodu](../experiments/asvspoof2019_la/transformer/fusion_model.py)
- Conformer aynı noktada dikkat ve evrişimi birleştiren tek bir blok kullanır. Evrişim çekirdeğinin boyutu 3'tür. Çıkış yine OC-Softmax'tir. [Model kodu](../experiments/asvspoof2019_la/conformer/fusion_model.py)

Transformer ve Conformer blokları T-ASP
sonrasında kalan dört kanal özeti üzerinde çalışır.

## Eğitim ve ölçüm

ASVspoof 2019 LA eğitiminde Adam optimizer kullanılır. Varsayılan öğrenme
oranı `5e-5` ve üst sınır 20 epoktur.
Öğrenme oranı kosinüs çizelgesiyle güncellenir. Doğrulama kaybı ve EER
ayrı ayrı izlenir. İkisi de yedi epok boyunca iyileşmezse eğitim durur.
Deneylerde birden fazla rastgele başlangıç değeri denenmiştir.

EER, sahte bir kaydı gerçek sayma ve gerçek bir kaydı sahte sayma
oranlarının birbirine en yakın olduğu eşikte hesaplanır. ASVspoof için
ayrıca konuşmacı doğrulama ve sahte ses tespitinin birlikte
değerlendirildiği minimum t-DCF değeri raporlanmıştır.

## Tekil model sonuçları

Tablolar, kayıtlı deneylerden her mimari için en düşük EER veren tekil modeli
gösterir. EER, Accuracy, F1-Score, Precision ve Recall yüzde olarak verilmiştir.

### ASVspoof 2019 LA

| Model | EER | min t-DCF | Accuracy | F1-Score | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Orig_012` | 0,1222 | 0,0033 | 99,88 | 99,93 | 99,99 | 99,88 |
| `OC_27_Loss` | 0,3505 | 0,0104 | 99,65 | 99,81 | 99,96 | 99,65 |
| `Trans_13_Loss` | 0,1768 | 0,0049 | 99,82 | 99,90 | 99,98 | 99,82 |
| `Conf_7777_EER` | 0,1792 | 0,0051 | 99,82 | 99,90 | 99,98 | 99,82 |

[ASVspoof 2019 LA deney sonuçları](../results/asvspoof2019_results.txt)

### ASVspoof 2021 LA

| Model | EER | min t-DCF | Accuracy | F1-Score | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Orig_012` | 7,7064 | 0,3811 | 92,29 | 95,56 | 99,06 | 92,29 |
| `OC_27_EER` | 9,0992 | 0,4259 | 90,90 | 94,72 | 98,88 | 90,90 |
| `Trans_13_Loss` | 8,1292 | 0,4042 | 91,87 | 95,31 | 99,01 | 91,87 |
| `Conf_7777_EER` | 13,3115 | 0,5130 | 86,69 | 92,13 | 98,29 | 86,69 |

[ASVspoof 2021 LA deney sonuçları](../results/asvspoof2021_results.txt)

### Fake-or-Real, normalize edilmiş sürüm

| Model | Seçim ölçütü | EER | Accuracy | F1-Score | Precision | Recall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `orijinal_seed_666` | EER | 1,1392 | 97,95 | 98,01 | 97,18 | 98,86 |
| `orijinal_ocsoftmax_seed_13` | Kayıp | 0,5485 | 99,42 | 99,43 | 99,41 | 99,45 |
| `transformer_seed_666` | EER | 1,3924 | 98,60 | 98,63 | 98,65 | 98,61 |
| `conformer_seed_7777` | EER | 2,0675 | 97,93 | 97,97 | 98,02 | 97,93 |

[Normalize edilmiş Fake-or-Real deney sonuçları](../results/for_normalized_results.txt)

## Bulgular

Referans model iki ASVspoof değerlendirmesinde de en düşük tekil model EER'yi
verdi. Aynı modelin EER'si 2019 LA'daki %0,1222'den 2021 LA'da %7,7064'e çıktı.
Normalize edilmiş Fake-or-Real deneyinde en düşük EER OC-Softmax modeline aitti.

İki saniyelik Fake-or-Real deneyinin bir serisinde model seçimi için
değerlendirme kümesi kullanıldı.
[İki saniyelik Fake-or-Real deney sonuçları](../results/for_original_2s_results.txt)
