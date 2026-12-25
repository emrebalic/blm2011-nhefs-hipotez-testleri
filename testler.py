"""Beş araştırma sorusu: hipotezler, varsayımlar, hesaplama ve yorum."""
from collections.abc import Callable
from dataclasses import dataclass

from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

import istatistik as ist

YON_ADI = {"cift": "Çift yönlü", "sag": "Tek yönlü (sağ kuyruk)", "sol": "Tek yönlü (sol kuyruk)"}
_SCIPY_YON = {"cift": "two-sided", "sag": "greater", "sol": "less"}
_SM_YON = {"cift": "two-sided", "sag": "larger", "sol": "smaller"}

PAKET = 20  # bir paketteki sigara sayısı


@dataclass
class Cikti:
    sonuc: ist.Sonuc
    kutuphane: tuple  # hazır fonksiyondan gelen (istatistik, p)
    kutuphane_adi: str
    varsayimlar: list  # (başlık, açıklama, sağlanıyor mu)


@dataclass
class Test:
    ad: str
    soru: str
    h0: str
    h1: str
    yon: str
    gerekce: str
    formul: str
    hesapla: Callable
    yorum: Callable  # (Sonuc, H₀ reddedildi mi) -> metin


def tr(sayi, basamak=2):
    """Sayıyı Türkçe ondalık virgülüyle yazar."""
    return f"{sayi:.{basamak}f}".replace(".", ",")


def tr_p(p):
    return "< 0,0001" if p < 0.0001 else f"= {tr(p, 4)}"


def aykirisiz(seri):
    alt, ust = ist.aykiri_sinirlar(seri.tolist())
    return seri[seri.between(alt, ust)]


def _normallik(ad, x):
    c = ist.carpiklik(x)
    return (f"Normallik ({ad})",
            f"n = {len(x)}, çarpıklık = {tr(c)}. Örneklem büyük olduğu için Merkezi Limit "
            "Teoremi gereği ortalamanın dağılımı yaklaşık normal kabul edilir.",
            len(x) >= 30)


BAGIMSIZLIK = ("Gözlemlerin bağımsızlığı",
               "Her satır farklı bir kişidir. NHEFS karmaşık bir örnekleme planıyla toplandı; "
               "burada basit rastgele örneklem gibi ele alınıyor.", True)


# ---------------------------------------------------------------- 1
def _tek_t(df, aykiri_cikar=False, **_):
    x = df["gunluk_sigara"].dropna()
    x = aykirisiz(x) if aykiri_cikar else x
    s = ist.tek_orneklem_t(x.tolist(), PAKET, "cift")
    k = stats.ttest_1samp(x, PAKET, alternative=_SCIPY_YON["cift"])
    return Cikti(s, (k.statistic, k.pvalue), "scipy.stats.ttest_1samp",
                 [BAGIMSIZLIK, _normallik("günlük sigara", x.tolist())])


def _tek_t_yorum(s, ret):
    m = tr(s.ara["x̄"])
    if ret:
        yon = "üzerinde" if s.istatistik > 0 else "altında"
        return (f"Günlük ortalama {m} sigara, bir paketten (20) istatistiksel olarak anlamlı biçimde "
                f"farklıdır; örneklem ortalaması 20'nin {yon}dir. Fark {tr(abs(s.ara['x̄'] - PAKET))} "
                "sigara olduğu için pratikte küçüktür.")
    return (f"Örneklem ortalaması {m} sigaradır; ancak bu fark, ortalamanın 20'den farklı olduğunu "
            "söylemek için yeterli kanıt değildir.")


# ---------------------------------------------------------------- 2
def _tek_oran(df, **_):
    k_a = df["kilo_aldi"].dropna()
    x, n = int((k_a == "Kilo aldı").sum()), len(k_a)
    s = ist.tek_oran_z(x, n, 0.5, "sag")
    k = proportions_ztest(x, n, value=0.5, alternative=_SM_YON["sag"], prop_var=0.5)
    return Cikti(s, k, "statsmodels proportions_ztest", [
        BAGIMSIZLIK,
        ("Normal yaklaşım koşulu", f"n·p₀ = {tr(n * 0.5, 0)} ve n·(1 - p₀) = {tr(n * 0.5, 0)}; "
                                   "ikisi de 10'dan büyük.", n * 0.5 >= 10)])


def _tek_oran_yorum(s, ret):
    y = tr(100 * s.ara["p̂"], 1)
    if ret:
        return (f"1971-1982 arasında kilo alanların oranı: %{y}. Kilo alanların çoğunlukta olduğu "
                "istatistiksel olarak desteklenir.")
    return f"Kilo alanların oranı: %{y}. Çoğunlukta olduklarını söylemek için kanıt yetersizdir."


# ---------------------------------------------------------------- 3
def _bagimsiz(df, aykiri_cikar=False, esit_varyans=False, **_):
    d = df.dropna(subset=["kilo_farki"])
    a = d.loc[d["birakti"] == "Bıraktı", "kilo_farki"]
    b = d.loc[d["birakti"] == "Bırakmadı", "kilo_farki"]
    if aykiri_cikar:
        a, b = aykirisiz(a), aykirisiz(b)
    s = ist.bagimsiz_t(a.tolist(), b.tolist(), "sag", esit_varyans)
    k = stats.ttest_ind(a, b, equal_var=esit_varyans, alternative=_SCIPY_YON["sag"])
    lev = stats.levene(a, b)
    esit = lev.pvalue >= 0.05
    return Cikti(s, (k.statistic, k.pvalue), f"scipy.stats.ttest_ind(equal_var={esit_varyans})", [
        BAGIMSIZLIK,
        ("Grupların bağımsızlığı", "Bir kişi yalnızca bir gruptadır: sigarayı bıraktı ya da bırakmadı.", True),
        _normallik("bırakanlar", a.tolist()),
        _normallik("bırakmayanlar", b.tolist()),
        ("Varyansların eşitliği",
         f"s₁ = {tr(s.ara['s₁'])}, s₂ = {tr(s.ara['s₂'])}; Levene testi p {tr_p(lev.pvalue)}. "
         + ("Varyanslar eşit kabul edilebilir." if esit
            else "Varyanslar eşit görünmüyor, bu yüzden Welch t-testi daha uygundur."),
         esit or not esit_varyans)])


def _bagimsiz_yorum(s, ret):
    a, b = tr(s.ara["x̄₁"]), tr(s.ara["x̄₂"])
    if ret:
        return (f"Sigarayı bırakanlar ortalama {a} kg, bırakmayanlar {b} kg almıştır. Bırakanların "
                "daha çok kilo aldığı istatistiksel olarak desteklenir. Veri gözlemsel olduğu için "
                "bu sonuç tek başına neden-sonuç ilişkisi kanıtlamaz.")
    return (f"Ortalama kilo artışı bırakanlarda {a} kg, bırakmayanlarda {b} kg; bırakanların daha "
            "çok kilo aldığını söylemek için kanıt yetersizdir.")


# ---------------------------------------------------------------- 4
def _bagimli(df, aykiri_cikar=False, **_):
    d = df.dropna(subset=["kilo_1971", "kilo_1982"])
    if aykiri_cikar:
        d = d.loc[aykirisiz(d["kilo_farki"]).index]
    s = ist.bagimli_t(d["kilo_1971"].tolist(), d["kilo_1982"].tolist(), "cift")
    k = stats.ttest_rel(d["kilo_1982"], d["kilo_1971"], alternative=_SCIPY_YON["cift"])
    return Cikti(s, (k.statistic, k.pvalue), "scipy.stats.ttest_rel", [
        ("Eşleştirme", "Her çift aynı kişinin 1971 ve 1982 kilosudur.", True),
        BAGIMSIZLIK,
        _normallik("kilo farkları", d["kilo_farki"].tolist())])


def _bagimli_yorum(s, ret):
    f = tr(abs(s.ara["d̄"]))
    if ret:
        return (f"Aynı kişilerin ortalama kilosu {tr(s.ara['x̄ önce'])} kg'dan {tr(s.ara['x̄ sonra'])} kg'a "
                f"{'çıkmıştır' if s.ara['d̄'] > 0 else 'inmiştir'}. Ortalama {f} kg'lık değişim "
                "istatistiksel olarak anlamlıdır.")
    return f"Ortalama değişim {f} kg'dır; kilonun değiştiğini söylemek için kanıt yetersizdir."


# ---------------------------------------------------------------- 5
def _iki_oran(df, **_):
    k_b = df.loc[df["cinsiyet"] == "Kadın", "birakti"] == "Bıraktı"
    e_b = df.loc[df["cinsiyet"] == "Erkek", "birakti"] == "Bıraktı"
    x1, n1, x2, n2 = int(k_b.sum()), len(k_b), int(e_b.sum()), len(e_b)
    s = ist.iki_oran_z(x1, n1, x2, n2, "cift")
    k = proportions_ztest([x1, x2], [n1, n2], alternative=_SM_YON["cift"])
    ph = s.ara["p̂ (birleşik)"]
    en_az = min(n1 * ph, n1 * (1 - ph), n2 * ph, n2 * (1 - ph))
    return Cikti(s, k, "statsmodels proportions_ztest", [
        BAGIMSIZLIK,
        ("Grupların bağımsızlığı", "Kadın ve erkek grupları ayrı kişilerden oluşur.", True),
        ("Normal yaklaşım koşulu", f"Beklenen en küçük sayı n·p̂ = {tr(en_az, 0)}; 10'dan büyük.", en_az >= 10)])


def _iki_oran_yorum(s, ret):
    k, e = tr(100 * s.ara["p̂₁"], 1), tr(100 * s.ara["p̂₂"], 1)
    if ret:
        return (f"Sigarayı bırakma oranı kadınlarda %{k}, erkeklerde %{e}'dir. İki oran arasındaki "
                "fark istatistiksel olarak anlamlıdır.")
    return f"Bırakma oranı kadınlarda %{k}, erkeklerde %{e}; oranların farklı olduğunu söylemek için kanıt yetersizdir."


TESTLER = [
    Test("Tek örneklem ortalama t-testi",
         "1971'de sigara içenlerin günlük ortalama sigara sayısı bir paketten (20) farklı mıdır?",
         "μ = 20", "μ ≠ 20", "cift",
         "Tek bir grubun ortalaması bilinen bir değerle karşılaştırılıyor ve kitle standart sapması "
         "bilinmiyor. Soru \"farklı mı\" diye sorduğu için test çift yönlüdür.",
         r"t = \frac{\bar{x} - \mu_0}{s / \sqrt{n}}, \quad sd = n - 1",
         _tek_t, _tek_t_yorum),
    Test("Tek örneklem oran z-testi",
         "1971-1982 arasında kilo alanlar çoğunlukta mıdır (oran %50'den büyük müdür)?",
         "p = 0,50", "p > 0,50", "sag",
         "Değişken iki sonuçludur (kilo aldı / almadı) ve tek bir oran sabit bir değerle "
         "karşılaştırılıyor. \"Çoğunluk\" yalnızca büyük yönü ilgilendirdiği için test sağ kuyrukludur.",
         r"z = \frac{\hat{p} - p_0}{\sqrt{p_0 (1 - p_0) / n}}",
         _tek_oran, _tek_oran_yorum),
    Test("Bağımsız iki örneklem ortalama t-testi",
         "Sigarayı bırakanlar, bırakmayanlardan ortalama olarak daha çok mu kilo almıştır?",
         "μ₁ = μ₂", "μ₁ > μ₂", "sag",
         "Farklı kişilerden oluşan iki grubun ortalamaları karşılaştırılıyor (1: bırakanlar, "
         "2: bırakmayanlar). \"Daha çok mu\" sorusu tek yönlüdür.",
         r"t = \frac{\bar{x}_1 - \bar{x}_2}{\sqrt{s_1^2/n_1 + s_2^2/n_2}}",
         _bagimsiz, _bagimsiz_yorum),
    Test("Bağımlı iki örneklem ortalama t-testi",
         "Aynı kişilerin 1971 ve 1982 kiloları arasında ortalama bir fark var mıdır?",
         "μ_d = 0", "μ_d ≠ 0", "cift",
         "İki ölçüm aynı kişiden alındığı için örneklemler bağımlıdır; test kişi içi farklara "
         "uygulanır. Artış ya da azalış önceden varsayılmadığı için test çift yönlüdür.",
         r"t = \frac{\bar{d}}{s_d / \sqrt{n}}, \quad sd = n - 1",
         _bagimli, _bagimli_yorum),
    Test("İki örneklem oran z-testi",
         "Kadınların ve erkeklerin sigarayı bırakma oranları farklı mıdır?",
         "p₁ = p₂", "p₁ ≠ p₂", "cift",
         "İki bağımsız grubun (1: kadın, 2: erkek) iki sonuçlu bir değişkendeki oranları "
         "karşılaştırılıyor. Hangi oranın büyük olduğu önceden varsayılmadığı için test çift yönlüdür.",
         r"z = \frac{\hat{p}_1 - \hat{p}_2}{\sqrt{\hat{p}(1-\hat{p})(1/n_1 + 1/n_2)}}",
         _iki_oran, _iki_oran_yorum),
]


def alfa_aciklamasi(sonuc):
    """Üç anlamlılık düzeyindeki kararların değişip değişmediğini açıklar."""
    ret = [a for a in ist.ALFALAR if sonuc.ret_p(a)]
    if len(ret) == len(ist.ALFALAR):
        return ("Karar üç düzeyde de aynıdır: p-değeri en küçük α olan 0,01'in bile altında olduğu için "
                "H₀ her düzeyde reddedilir.")
    if not ret:
        return ("Karar üç düzeyde de aynıdır: p-değeri en büyük α olan 0,10'dan da büyük olduğu için "
                "H₀ hiçbir düzeyde reddedilemez.")
    red = " ve ".join(tr(a) for a in ret)
    kal = " ve ".join(tr(a) for a in ist.ALFALAR if a not in ret)
    return (f"Karar α seçimine bağlıdır: H₀, α = {red} düzeyinde reddedilir, α = {kal} düzeyinde "
            "reddedilemez. α büyüdükçe ret bölgesi genişler; reddetmek kolaylaşır ama doğru bir H₀'ı "
            "yanlışlıkla reddetme (I. tip hata) riski de artar.")
