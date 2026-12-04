# Derin Öğrenme ile Hisse Trendi Sınıflandırma

Geçmiş fiyat ve gösterge dizilerinden hisse trendini sınıflandıran CNN–LSTM deneyi. Not defteri modeli eğitir ve test eder. FastAPI uygulaması hisse bazında yön değişimlerini fiyat grafiğinde gösterir.

**Teknolojiler** · Python · Jupyter · TensorFlow/Keras · scikit-learn · FastAPI · Jinja2 · Plotly

## Mimari

```mermaid
flowchart LR
    excel["Etiketli hisse verisi"] --> windows["60 işlem günlük pencereler"]
    windows --> cnn["Dört Conv1D kolu"]
    cnn --> lstm["LSTM · yön sınıflandırması"]
    lstm --> api["FastAPI · tahmin verisi"]
    api --> chart["Plotly · fiyat ve yön değişimi"]
```

Model, EMA, Kalman, KAMA ve fiyat/hacim/XU100 özelliklerini ayrı kollarda işler. API, ardışık aynı sınıfları eleyerek grafikte yönün değiştiği noktaları gösterir.

## Eğitim ve tahmin ne zaman çalışır?

| Aşama | Tetikleyici ve çıktı |
| :--- | :--- |
| Eğitim ve test | Jupyter not defteri çalıştırıldığında etiketli Excel verisi işlenir. Model ve ölçekleyiciler kaydedilir, ayrılan test bölümünün sınıflandırma sonuçları çizilir. |
| API başlangıcı | FastAPI başlatıldığında Keras modeli, ölçekleyiciler ve hisse verisi belleğe alınır. |
| Web tahmini | Hisse seçildikten sonra `/plot-data/{ticker}` isteği, o hissenin mevcut tarihsel verisini 60 seanslık pencerelerle puanlar. Grafik, fiyat serisini ve modelin yön değiştirdiği noktaları birlikte gösterir. |

Modelin hedefi, etiketli veri tablosundaki sıradaki trend sınıfıdır. Bu düzen, belirli bir seans sayısı kadar erken sinyal üreten diğer portföy projelerinden farklı bir deney tasarımıdır.

## Model ve veri

- [features_labeled.xlsx](features_labeled.xlsx) hisse, tarih, teknik göstergeler ve ikili trend etiketi içerir. Model bir önceki 60 işlem gününden 18 öznitelik alır.
- Girdiler EMA, Kalman, KAMA ve fiyat/hacim/XU100 olmak üzere dört gruba ayrılır. Her grup ayrı Conv1D katmanlarından geçer. Birleştirilen diziler LSTM katmanlarına verilir. Modelde L2 düzenlileştirmesi kullanılır.
- [Eğitim not defteri](model_with_L2.ipynb), her hissenin satırlarını %70 eğitim, %15 doğrulama ve %15 test olarak ayırır. Ölçekleyicileri eğitim bölümüne uyarlar ve ayrılan test bölümünde karışıklık matrisini gösterir.
- [API](main.py) seçilen hissenin verilerinden aynı genişlikte pencereler oluşturur. Arka arkaya gelen aynı tahminleri teke indirir. [Plotly arayüzü](templates/index.html) böylece yön değişimlerini işaretler.

## Eğitim ve test çıktıları

Aşağıdaki grafikler [eğitim not defterindeki](model_with_L2.ipynb) kayıtlı çalıştırmadan alınmıştır. Solda eğitim ve doğrulama kaybı, sağda ayrılan test bölümünün ROC eğrisi var. ROC AUC değeri bu çalıştırmada **0,840** olarak kaydedilmiş.

| Eğitim ve doğrulama kaybı | Test ROC eğrisi |
| --- | --- |
| ![Epoch başına eğitim ve doğrulama kaybı](docs/egitim-kaybi.png) | ![Test ROC eğrisi, AUC 0,840](docs/roc-egrisi.png) |

## Klasör yapısı

`templates/` web şablonunu, `docs/` eğitim grafiklerini içerir. API giriş noktası `main.py` ve eğitim not defteri kök dizindedir.

## Çalıştırma

1. TensorFlow/Keras, pandas, NumPy, openpyxl, scikit-learn, joblib ve matplotlib kurulu bir Jupyter ortamında [model_with_L2.ipynb](model_with_L2.ipynb) dosyasını repo kökünden çalıştırın.
2. Not defterinin ürettiği `best_trend_model_reg.h5` ile `scaler_ema.pkl`, `scaler_kalman.pkl`, `scaler_kama.pkl` ve `scaler_hlcv.pkl` dosyalarını repo köküne yerleştirin. Web uygulaması bunları başlangıçta yükler.
3. Uygulama `templates/index.html` şablonunu kullanır. Sunucuyu başlattıktan sonra `http://127.0.0.1:8000` adresinden hisseyi seçin.

```bash
python -m pip install fastapi uvicorn jinja2 python-multipart
python -m uvicorn main:app
```

Not defteri her hisse için ayrı ölçekleyici hesaplar ve yalnızca ilk hissenin ölçekleyicilerini dosyaya yazar. API bu dosyaları tüm hisselerde kullanır. Bu ölçekleme farkı, not defterindeki test ile web tahminlerini karşılaştırırken önemlidir.
