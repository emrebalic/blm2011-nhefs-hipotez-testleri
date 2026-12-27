"""NHEFS veri setini okur, kullanılacak değişkenleri seçer ve hazırlar."""
from pathlib import Path

import pandas as pd

VERI_YOLU = Path(__file__).parent / "veri" / "nhefs.csv"

# Analizde kullanılan sütunlar ve Türkçe karşılıkları
SUTUNLAR = {
    "seqn": "kisi_no",
    "age": "yas",
    "sex": "cinsiyet",
    "education": "egitim",
    "exercise": "egzersiz",
    "qsmk": "birakti",
    "smokeintensity": "gunluk_sigara",
    "wt71": "kilo_1971",
    "wt82": "kilo_1982",
}

# Grafik ve tablolarda görünen adlar
NICEL = {
    "gunluk_sigara": "Günlük sigara sayısı (1971)",
    "kilo_1971": "Kilo, 1971 (kg)",
    "kilo_1982": "Kilo, 1982 (kg)",
    "kilo_farki": "Kilo değişimi, 1982 - 1971 (kg)",
    "yas": "Yaş (1971)",
}
KATEGORIK = {
    "birakti": "Sigarayı bırakma durumu",
    "cinsiyet": "Cinsiyet",
    "kilo_aldi": "Kilo alma durumu",
    "egitim": "Eğitim düzeyi",
    "egzersiz": "Egzersiz düzeyi",
}

KODLAR = {
    "birakti": {0: "Bırakmadı", 1: "Bıraktı"},
    "cinsiyet": {0: "Erkek", 1: "Kadın"},
    "egitim": {
        1: "8. sınıf ve altı",
        2: "Lise terk",
        3: "Lise",
        4: "Üniversite terk",
        5: "Üniversite ve üstü",
    },
    "egzersiz": {0: "Çok", 1: "Orta", 2: "Az veya hiç"},
}


def ham_veri():
    """Kaggle'dan indirilen dosyayı değiştirmeden okur."""
    return pd.read_csv(VERI_YOLU)


def hazir_veri():
    """Ön işleme adımlarını uygular.

    1. 64 sütundan gereken 9 tanesi seçilir ve Türkçe adlandırılır.
    2. Sayısal kodlar etiketlere çevrilir (0/1 -> Erkek/Kadın gibi).
    3. Kilo farkı ve kilo alma durumu türetilir.

    1982 kilosu eksik olan kişiler silinmez; yalnızca kilo farkını kullanan
    testlerde dışarıda kalırlar.
    """
    df = ham_veri()[list(SUTUNLAR)].rename(columns=SUTUNLAR)
    for sutun, etiketler in KODLAR.items():
        df[sutun] = pd.Categorical(
            df[sutun].map(etiketler), categories=list(etiketler.values()), ordered=True
        )
    df["kilo_farki"] = df["kilo_1982"] - df["kilo_1971"]
    df["kilo_aldi"] = pd.Categorical(
        df["kilo_farki"].gt(0).map({True: "Kilo aldı", False: "Kilo almadı"}),
        categories=["Kilo almadı", "Kilo aldı"],
        ordered=True,
    )
    df.loc[df["kilo_farki"].isna(), "kilo_aldi"] = None
    return df
