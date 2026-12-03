# Derin Öğrenme ile Hisse Trendi Sınıflandırma

Hisse senetlerinin geçmiş göstergelerinden yükseliş ve düşüş sınıfları üreten bir CNN–LSTM deneyi. Eğitim Jupyter not defterinde yürütülür. FastAPI ve Plotly ile hazırlanan web arayüzü, tahmin edilen yön değişimlerini fiyat grafiğinde gösterir.

## Model ve veri

- [features_labeled.xlsx](features_labeled.xlsx) hisse, tarih, teknik göstergeler ve ikili trend etiketi içerir. Model bir önceki 60 işlem gününden 18 öznitelik alır.
- Girdiler EMA, Kalman, KAMA ve fiyat/hacim/XU100 olmak üzere dört gruba ayrılır. Her grup ayrı Conv1D katmanlarından geçer. Birleştirilen diziler LSTM katmanlarına verilir. Modelde L2 düzenlileştirmesi kullanılır.
- [Eğitim not defteri](model_with_L2.ipynb), her hissenin satırlarını %70 eğitim, %15 doğrulama ve %15 test olarak ayırır. Ölçekleyicileri eğitim bölümüne uyarlar ve ayrılan test bölümünde karışıklık matrisini gösterir.
- [API](main.py) seçilen hissenin verilerinden aynı genişlikte pencereler oluşturur. Arka arkaya gelen aynı tahminleri teke indirir. [Plotly arayüzü](index.html) böylece yön değişimlerini işaretler.

## Çalıştırma

1. TensorFlow/Keras, pandas, NumPy, openpyxl, scikit-learn, joblib ve matplotlib kurulu bir Jupyter ortamında [model_with_L2.ipynb](model_with_L2.ipynb) dosyasını repo kökünden çalıştırın.
2. Not defterinin ürettiği `best_trend_model_reg.h5` ile `scaler_ema.pkl`, `scaler_kalman.pkl`, `scaler_kama.pkl` ve `scaler_hlcv.pkl` dosyalarını repo köküne yerleştirin. Web uygulaması bunları başlangıçta yükler.
3. `index.html` dosyasını `templates/index.html` yoluna kopyalayın. Sunucuyu başlattıktan sonra `http://127.0.0.1:8000` adresinden hisseyi seçin.

```bash
python -m pip install fastapi uvicorn jinja2 python-multipart
python -m uvicorn main:app
```

Not defteri her hisse için ayrı ölçekleyici hesaplar ve yalnızca ilk hissenin ölçekleyicilerini dosyaya yazar. API bu dosyaları tüm hisselerde kullanır. Bu ölçekleme farkı, not defterindeki test ile web tahminlerini karşılaştırırken önemlidir.
