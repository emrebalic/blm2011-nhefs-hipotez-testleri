# NHEFS Veri Seti Üzerinde Hipotez Testleri

BLM2011 İstatistik ve Olasılık Hesapları dersi projesi. Sigarayı bırakma ile kilo değişimi arasındaki ilişki, beş hipotez testiyle inceleniyor.

**Canlı uygulama:** https://emrebalic.github.io/blm2011-nhefs-hipotez-testleri/ (kurulum gerekmez, ilk açılış bir dakika kadar sürebilir)

## Çalıştırma

Python 3.11 veya üstü gerekir.

```
git clone https://github.com/emrebalic/blm2011-nhefs-hipotez-testleri.git
cd blm2011-nhefs-hipotez-testleri
pip install -r requirements.txt
python -m streamlit run app.py
```

Arayüz tarayıcıda `http://localhost:8501` adresinde açılır.

## Arayüz

| Sayfa | İçerik |
|---|---|
| Veri seti | Kaynak, değişkenler ve ön işleme adımları |
| Betimsel istatistikler | Özet tablo, kovaryans matrisi, histogram, kutu grafiği ve kategorik grafikler |
| Hipotez testleri | Seçilen testin 11 adımı, dağılım grafiği ve kütüphane doğrulaması |
| Karşılaştırmalı analiz | Beş testin α = 0,01, 0,05 ve 0,10 kararları |

Hipotez testleri sayfasında α değiştirilebilir. t-testlerinde aykırı değerler çıkarılabilir, bağımsız t-testinde Welch ile eşit varyans (pooled) yöntemi arasında geçiş yapılabilir.

## Araştırma soruları

| Test | Soru | H₁ |
|---|---|---|
| Tek örneklem t | Günlük sigara ortalaması bir paketten (20) farklı mı? | μ ≠ 20 |
| Tek oran z | Kilo alanlar çoğunlukta mı? | p > 0,50 |
| Bağımsız t | Bırakanlar bırakmayanlardan daha çok mu kilo aldı? | μ₁ > μ₂ |
| Bağımlı t | 1971 ve 1982 kiloları farklı mı? | μ_d ≠ 0 |
| İki oran z | Kadın ve erkeklerin bırakma oranı farklı mı? | p₁ ≠ p₂ |

## Dosyalar

| Dosya | Görev |
|---|---|
| `istatistik.py` | Formüllerin elle kodlanmış hali |
| `testler.py` | Araştırma soruları, varsayımlar, yorumlar ve kütüphane karşılaştırması |
| `veri.py` | Veriyi okuma ve ön işleme |
| `grafikler.py` | Grafikler |
| `app.py` | Streamlit arayüzü |
| `tema.py` | Arayüzün renkleri ve biçimi |
| `rapor/` | Proje raporu (PDF) |
| `tests/` | Formülleri NumPy, SciPy ve statsmodels ile karşılaştıran testler (`python -m pytest`) |

Test istatistikleri formüllerle hesaplanır. SciPy, hesaplamada yalnızca t ve z tablolarının yerine (kritik değer ve p-değeri için) kullanılır.

## Veri kaynağı

- Veri seti: [NHEFS: Smoking Cessation and 10-Year Weight Change (Kaggle, CC0)](https://www.kaggle.com/datasets/xlemonadex/smoking-cessation-and-10-year-weight-change)
- Asıl çalışma: [CDC, NHANES I Epidemiologic Follow-up Study](https://wwwn.cdc.gov/nchs/nhanes/nhefs/)
- Hernán MA, Robins JM. *Causal Inference: What If*. Chapman & Hall/CRC, 2020. [Kitap sayfası](https://miguelhernan.org/whatifbook)
