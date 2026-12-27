"""Derste öğrenilen formüllerin kodlanmış hali.

Betimsel istatistikler ve test istatistikleri burada elle hesaplanır.
scipy yalnızca t ve z tablolarının yerine kullanılır (kritik değer ve p-değeri).
Hazır test fonksiyonlarıyla karşılaştırma dogrulama.py dosyasındadır.
"""
from dataclasses import dataclass, field
from math import sqrt

from scipy.stats import norm, t as t_dagilimi

ALFALAR = (0.01, 0.05, 0.10)


# ---------------------------------------------------------------- betimsel

def ortalama(x):
    return sum(x) / len(x)


def varyans(x):
    """Örneklem varyansı: s² = Σ(xᵢ - x̄)² / (n - 1)"""
    m = ortalama(x)
    return sum((xi - m) ** 2 for xi in x) / (len(x) - 1)


def std_sapma(x):
    return sqrt(varyans(x))


def ceyrek(x, q):
    """q. yüzdelik; konum = (n - 1)·q, aradaki değer doğrusal bulunur."""
    s = sorted(x)
    konum = (len(s) - 1) * q
    alt = int(konum)
    ust = min(alt + 1, len(s) - 1)
    return s[alt] + (konum - alt) * (s[ust] - s[alt])


def kovaryans(x, y):
    """s_xy = Σ(xᵢ - x̄)(yᵢ - ȳ) / (n - 1)"""
    mx, my = ortalama(x), ortalama(y)
    return sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True)) / (len(x) - 1)


def carpiklik(x):
    """Σ(xᵢ - x̄)³ / (n·s³). Sıfıra yakınsa dağılım simetriktir."""
    m, s = ortalama(x), std_sapma(x)
    return sum((xi - m) ** 3 for xi in x) / (len(x) * s**3)


def aykiri_sinirlar(x):
    """1,5·IQR kuralı: Q1 - 1,5·IQR ile Q3 + 1,5·IQR dışı aykırıdır."""
    q1, q3 = ceyrek(x, 0.25), ceyrek(x, 0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def betimsel(x):
    x = [float(v) for v in x]
    alt, ust = aykiri_sinirlar(x)
    q1, q2, q3 = (ceyrek(x, q) for q in (0.25, 0.50, 0.75))
    return {
        "Gözlem sayısı": len(x),
        "Ortalama": ortalama(x),
        "Medyan": q2,
        "Varyans": varyans(x),
        "Standart sapma": std_sapma(x),
        "Minimum": min(x),
        "Q1": q1,
        "Q2": q2,
        "Q3": q3,
        "Maksimum": max(x),
        "IQR": q3 - q1,
        "Çarpıklık": carpiklik(x),
        "Aykırı alt sınır": alt,
        "Aykırı üst sınır": ust,
        "Aykırı değer sayısı": sum(v < alt or v > ust for v in x),
    }


# ---------------------------------------------------------------- hipotez testleri

@dataclass
class Sonuc:
    """Bir hipotez testinin hesaplanan değerleri."""

    istatistik: float
    yon: str  # "cift", "sag" veya "sol"
    sd: float | None = None  # serbestlik derecesi; z-testinde None
    ara: dict = field(default_factory=dict)  # formülde yerine konan ara değerler

    @property
    def harf(self):
        return "z" if self.sd is None else "t"

    @property
    def dagilim(self):
        return norm if self.sd is None else t_dagilimi(self.sd)

    @property
    def p(self):
        """p-değeri: H₀ doğruyken en az bu kadar uç bir sonuç görme olasılığı."""
        if self.yon == "cift":
            return 2 * self.dagilim.sf(abs(self.istatistik))
        if self.yon == "sag":
            return self.dagilim.sf(self.istatistik)
        return self.dagilim.cdf(self.istatistik)

    def kritik(self, alfa):
        """Ret bölgesini başlatan değer(ler)."""
        if self.yon == "cift":
            k = self.dagilim.isf(alfa / 2)
            return (-k, k)
        if self.yon == "sag":
            return (self.dagilim.isf(alfa),)
        return (self.dagilim.ppf(alfa),)

    def ret_kritik(self, alfa):
        """Kritik değer yöntemi: istatistik ret bölgesinde mi?"""
        k = self.kritik(alfa)
        if self.yon == "cift":
            return abs(self.istatistik) > k[1]
        if self.yon == "sag":
            return self.istatistik > k[0]
        return self.istatistik < k[0]

    def ret_p(self, alfa):
        """p-değeri yöntemi: p < α mı?"""
        return self.p < alfa


def tek_orneklem_t(x, mu0, yon):
    """t = (x̄ - μ₀) / (s / √n),  sd = n - 1"""
    n, m, s = len(x), ortalama(x), std_sapma(x)
    sh = s / sqrt(n)
    return Sonuc((m - mu0) / sh, yon, n - 1,
                 {"n": n, "x̄": m, "s": s, "μ₀": mu0, "Standart hata": sh})


def bagimsiz_t(x1, x2, yon, esit_varyans=False):
    """Bağımsız iki örneklem t-testi.

    Welch:         t = (x̄₁ - x̄₂) / √(s₁²/n₁ + s₂²/n₂)
    Eşit varyans:  t = (x̄₁ - x̄₂) / √(s_p²·(1/n₁ + 1/n₂)),  sd = n₁ + n₂ - 2
    """
    n1, n2 = len(x1), len(x2)
    m1, m2 = ortalama(x1), ortalama(x2)
    v1, v2 = varyans(x1), varyans(x2)
    ara = {"n₁": n1, "n₂": n2, "x̄₁": m1, "x̄₂": m2, "s₁": sqrt(v1), "s₂": sqrt(v2)}
    if esit_varyans:
        sd = n1 + n2 - 2
        vp = ((n1 - 1) * v1 + (n2 - 1) * v2) / sd
        sh = sqrt(vp * (1 / n1 + 1 / n2))
        ara["s_p"] = sqrt(vp)
    else:
        a, b = v1 / n1, v2 / n2
        sh = sqrt(a + b)
        sd = (a + b) ** 2 / (a**2 / (n1 - 1) + b**2 / (n2 - 1))
    ara["Standart hata"] = sh
    return Sonuc((m1 - m2) / sh, yon, sd, ara)


def bagimli_t(once, sonra, yon):
    """d = sonra - önce;  t = d̄ / (s_d / √n),  sd = n - 1"""
    d = [b - a for a, b in zip(once, sonra, strict=True)]
    n, m, s = len(d), ortalama(d), std_sapma(d)
    sh = s / sqrt(n)
    return Sonuc(m / sh, yon, n - 1,
                 {"n (çift)": n, "x̄ önce": ortalama(once), "x̄ sonra": ortalama(sonra),
                  "d̄": m, "s_d": s, "Standart hata": sh})


def tek_oran_z(basari, n, p0, yon):
    """z = (p̂ - p₀) / √(p₀(1 - p₀)/n)"""
    ph = basari / n
    sh = sqrt(p0 * (1 - p0) / n)
    return Sonuc((ph - p0) / sh, yon, None,
                 {"x": basari, "n": n, "p̂": ph, "p₀": p0, "Standart hata": sh})


def iki_oran_z(x1, n1, x2, n2, yon):
    """z = (p̂₁ - p̂₂) / √(p̂(1 - p̂)(1/n₁ + 1/n₂)),  p̂ = (x₁ + x₂)/(n₁ + n₂)"""
    p1, p2 = x1 / n1, x2 / n2
    ph = (x1 + x2) / (n1 + n2)
    sh = sqrt(ph * (1 - ph) * (1 / n1 + 1 / n2))
    return Sonuc((p1 - p2) / sh, yon, None,
                 {"x₁": x1, "n₁": n1, "x₂": x2, "n₂": n2, "p̂₁": p1, "p̂₂": p2,
                  "p̂ (birleşik)": ph, "Standart hata": sh})
