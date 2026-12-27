"""Histogram, kutu grafiği, kategorik grafik ve teorik dağılım grafikleri."""
import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from istatistik import ortalama, ceyrek

# Renkler arayüz temasıyla (tema.py) uyumludur
ZEMIN = "#2f1b7d"
LAVANTA, TURUNCU, SARI, MAVI = "#c5b3ff", "#ff9838", "#ffe935", "#5adcf7"
YAZI, SOLUK, IZGARA = "#ffffff", "#cdc2f5", "#46329f"

_virgul = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))


def _tr(v, b=2):
    return f"{v:.{b}f}".replace(".", ",").replace("-", "−")


def _eksen(genislik=9.0, yukseklik=3.6):
    # Figure doğrudan kurulur; pyplot Streamlit'te açık kalan şekiller biriktirir.
    fig = Figure(figsize=(genislik, yukseklik), dpi=150, layout="constrained", facecolor=ZEMIN)
    ax = fig.subplots()
    ax.set_facecolor(ZEMIN)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(SOLUK)
    ax.tick_params(colors=SOLUK, length=0, labelsize=9)
    ax.set_axisbelow(True)
    return fig, ax


def histogram(x, etiket, kutu_sayisi=30, renk=LAVANTA):
    x = np.asarray(x, float)
    fig, ax = _eksen()
    ax.grid(axis="y", color=IZGARA, lw=0.8)
    ax.hist(x, bins=kutu_sayisi, color=renk, edgecolor=ZEMIN, linewidth=1)
    ort, med = ortalama(x.tolist()), ceyrek(x.tolist(), 0.5)
    ax.axvline(ort, color=YAZI, lw=2, label=f"Ortalama {_tr(ort)}")
    ax.axvline(med, color=YAZI, lw=2, ls=":", label=f"Medyan {_tr(med)}")
    ax.legend(frameon=False, fontsize=9, labelcolor=YAZI)
    ax.set_xlabel(etiket, color=YAZI)
    ax.set_ylabel("Kişi sayısı", color=YAZI)
    ax.xaxis.set_major_formatter(_virgul)
    return fig


def kutu(gruplar, etiket, renk=LAVANTA):
    """gruplar: {ad: değerler}. Bıyıklar 1,5·IQR kuralına göre çizilir."""
    fig, ax = _eksen(yukseklik=1.3 + 0.8 * len(gruplar))
    ax.grid(axis="x", color=IZGARA, lw=0.8)
    ax.boxplot(
        [np.asarray(v, float) for v in gruplar.values()], orientation="horizontal",
        tick_labels=list(gruplar), widths=0.5, patch_artist=True, whis=1.5,
        boxprops={"facecolor": renk + "59", "edgecolor": renk, "linewidth": 1.5},
        medianprops={"color": YAZI, "linewidth": 2},
        whiskerprops={"color": renk, "linewidth": 1.5}, capprops={"color": renk, "linewidth": 1.5},
        flierprops={"marker": "o", "markersize": 4, "markerfacecolor": SARI,
                    "markeredgecolor": ZEMIN, "markeredgewidth": 0.4},
    )
    ax.invert_yaxis()
    ax.set_xlabel(f"{etiket}  (sarı noktalar: aykırı değerler)", color=YAZI)
    ax.xaxis.set_major_formatter(_virgul)
    if len(gruplar) == 1:
        ax.set_yticks([])
    return fig


def kategorik(seri, renk=LAVANTA):
    """Her kategorinin kişi sayısını ve yüzdesini gösteren çubuk grafik."""
    s = seri.dropna().value_counts(sort=False)
    fig, ax = _eksen(yukseklik=0.8 + 0.5 * len(s))
    ax.barh(s.index.astype(str), s.to_numpy(), color=renk, height=0.6)
    for i, v in enumerate(s):
        ax.text(v, i, f"  {v} (%{_tr(100 * v / s.sum(), 1)})", va="center", color=YAZI, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, s.max() * 1.22)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", colors=YAZI)
    return fig


def oran_karsilastirma(df, grup, sonuc, basari, renk=LAVANTA):
    """Her gruptaki 'basari' yüzdesini yan yana gösterir."""
    oran = (df[sonuc] == basari).groupby(df[grup], observed=True).mean() * 100
    fig, ax = _eksen(yukseklik=0.8 + 0.5 * len(oran))
    ax.barh(oran.index.astype(str), oran.to_numpy(), color=renk, height=0.6)
    for i, v in enumerate(oran):
        ax.text(v, i, f"  %{_tr(v, 1)}", va="center", color=YAZI, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, oran.max() * 1.22)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="y", colors=YAZI)
    ax.set_title(f"{basari} oranı", loc="left", fontsize=10, color=YAZI)
    return fig


def test_dagilimi(sonuc, alfa):
    """Teorik dağılım: ret bölgesi, hesaplanan istatistik ve p-değeri alanı."""
    ist, dag = sonuc.istatistik, sonuc.dagilim
    sinir = max(4.5, abs(ist) * 1.15)
    x = np.linspace(-sinir, sinir, 4000)
    y = dag.pdf(x)
    fig, ax = _eksen(9.0, 4.2)
    ax.plot(x, y, color=SOLUK, lw=2)

    # Ret bölgesi
    k = sonuc.kritik(alfa)
    if sonuc.yon == "cift":
        ret = np.abs(x) >= k[1]
        p_alan = np.abs(x) >= abs(ist)
    elif sonuc.yon == "sag":
        ret, p_alan = x >= k[0], x >= ist
    else:
        ret, p_alan = x <= k[0], x <= ist
    ax.fill_between(x, y, where=ret, color=TURUNCU, alpha=0.75, lw=0,
                    label=f"Ret bölgesi (α = {_tr(alfa)})")
    # p-değerine karşılık gelen alan (taralı)
    ax.fill_between(x, y, where=p_alan, facecolor="none", edgecolor=MAVI, hatch="////", lw=0,
                    label="p-değeri alanı")

    tepe = dag.pdf(0)
    for kv in k:
        ax.plot([kv, kv], [0, tepe * 0.45], color=TURUNCU, lw=1.5, ls="--")
        # Yazı dışa doğru durur; istatistik çok yakınsa ondan uzak tarafa geçer
        yakin = abs(ist - kv) < 0.2 * sinir
        saga = kv > ist if yakin else kv > 0
        ax.annotate(f"kritik\n{_tr(kv, 3)}", (kv, tepe * 0.45), xytext=(5 if saga else -5, 0),
                    textcoords="offset points", ha="left" if saga else "right", va="top",
                    fontsize=8.5, color=YAZI)
    ax.plot([ist, ist], [0, tepe * 0.72], color=SARI, lw=2.5, label="Test istatistiği")
    ax.text(ist, tepe * 0.74, f"{sonuc.harf} = {_tr(ist, 3)}", ha="center", va="bottom",
            fontsize=10, fontweight="bold", color=YAZI)
    p_yazi = "p < 0,0001" if sonuc.p < 0.0001 else f"p = {_tr(sonuc.p, 4)}"
    if sonuc.p < 0.005:
        p_yazi += "\n(taralı alan gözle zor\ngörülecek kadar küçük)"
    ax.text(0.01, 0.98, p_yazi, transform=ax.transAxes, va="top", fontsize=9, color=YAZI)

    ad = "Standart normal dağılım" if sonuc.sd is None else f"t dağılımı (sd = {_tr(sonuc.sd, 1).removesuffix(',0')})"
    ax.set_title(ad, loc="left", fontsize=10, color=YAZI)
    ax.set_xlabel(sonuc.harf, color=YAZI)
    ax.set_yticks([])
    ax.set_ylim(0, tepe * 1.12)
    ax.set_xlim(-sinir, sinir)
    ax.xaxis.set_major_formatter(_virgul)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=3,
              labelcolor=YAZI)
    return fig
