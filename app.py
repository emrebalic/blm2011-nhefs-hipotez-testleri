"""Proje arayüzü. Çalıştırmak için: streamlit run app.py"""
import pandas as pd
import streamlit as st

import grafikler as g
import istatistik as ist
import tema
from testler import TESTLER, YON_ADI, alfa_aciklamasi, tr, tr_p
from veri import KATEGORIK, NICEL, ham_veri, hazir_veri

KAGGLE = "https://www.kaggle.com/datasets/xlemonadex/smoking-cessation-and-10-year-weight-change"

st.set_page_config(page_title="NHEFS Hipotez Testleri", layout="wide")
tema.uygula()


@st.cache_data
def yukle():
    return ham_veri(), hazir_veri()


ham, df = yukle()


def sayi(v):
    return tr(v, 0) if float(v).is_integer() else tr(v, 4)


def dagilim_yorumu(x):
    c = ist.carpiklik(x)
    if abs(c) < 0.5:
        sekil = "yaklaşık simetriktir"
    else:
        sekil = "sağa çarpıktır" if c > 0 else "sola çarpıktır"
    alt, ust = ist.aykiri_sinirlar(x)
    n = sum(v < alt or v > ust for v in x)
    return (f"Çarpıklık {tr(c)}; dağılım {sekil}. 1,5·IQR kuralına göre {n} aykırı değer var "
            f"(gözlemlerin %{tr(100 * n / len(x), 1)} kadarı).")


def sayfa_veri():
    st.header("Veri seti")
    st.write(
        "**NHEFS**, 1971-1975'te yapılan bir ABD sağlık araştırmasının takip çalışmasıdır. Bu dosya, "
        "başlangıçta sigara içen 25-74 yaş arası kişileri ve 1982'deki takip ölçümlerini içerir."
    )
    tema.sayi_karolari([
        (len(ham), "gözlem", "#c5b3ff", tema.KOYU),
        (ham.shape[1], "değişken", "#0b63f3", "#ffffff"),
        (9, "analizde kullanılan sütun", "#ffe935", tema.KOYU),
        (int(df["kilo_1982"].isna().sum()), "kişinin 1982 kilosu eksik", "#ff86d3", tema.KOYU),
    ])
    st.markdown(f"Kaynak: [Kaggle - NHEFS]({KAGGLE})")

    st.subheader("Kullanılan değişkenler")
    st.table(pd.DataFrame(
        [(ad, "Nicel") for ad in NICEL.values()] + [(ad, "Kategorik") for ad in KATEGORIK.values()],
        columns=["Değişken", "Tür"]).set_index("Değişken"))

    st.subheader("Ön işleme")
    st.markdown(
        "1. 64 sütundan 9'u seçildi ve Türkçe adlandırıldı.\n"
        "2. Sayısal kodlar etiketlere çevrildi (0/1 → Erkek/Kadın gibi).\n"
        "3. Kilo değişimi (1982 - 1971) ve kilo alma durumu türetildi.\n"
        "4. Tekrarlanan kayıt bulunmadı. 1982 kilosu eksik 63 kişi silinmedi; yalnızca kilo "
        "değişimini kullanan testlerin dışında kaldı (n = 1566).\n"
        "5. Aykırı değerler gerçek ölçüm olabileceği için silinmedi. Etkileri, test sayfasındaki "
        "seçenekle görülebilir."
    )
    with st.expander("Hazırlanmış veriyi göster"):
        st.dataframe(df, hide_index=True)


def sayfa_betimsel():
    st.header("Betimsel istatistikler")
    tablo = {ad: ist.betimsel(df[s].dropna().tolist()) for s, ad in NICEL.items()}
    with st.container(key="kutu_tablo"):
        st.table(pd.DataFrame(tablo).map(sayi))

    st.subheader("Kovaryans matrisi")
    tam = df[list(NICEL)].dropna()
    with st.container(key="kutu_kovaryans"):
        st.table(pd.DataFrame(
            {NICEL[a]: {NICEL[b]: tr(ist.kovaryans(tam[a].tolist(), tam[b].tolist())) for b in NICEL}
             for a in NICEL}))
    st.caption(f"Tüm değerleri tam olan {len(tam)} kişi üzerinden. Artı işaret iki değişkenin birlikte "
               "arttığını, eksi işaret biri artarken diğerinin azaldığını gösterir.")

    st.subheader("Nicel değişkenler")
    s = st.selectbox("Değişken", list(NICEL), format_func=NICEL.get)
    x = df[s].dropna().tolist()
    with st.container(key="kutu_nicel"):
        st.pyplot(g.histogram(x, NICEL[s]))
        st.pyplot(g.kutu({"": x}, NICEL[s]))
        st.write(dagilim_yorumu(x))

    st.subheader("Kategorik değişkenler")
    k = st.selectbox("Kategorik değişken", list(KATEGORIK), format_func=KATEGORIK.get)
    with st.container(key="kutu_kategorik"):
        st.pyplot(g.kategorik(df[k]))


def veri_grafigi(no):
    renk = tema.TEST_RENK[no][0]
    if no == 0:
        return g.histogram(df["gunluk_sigara"], NICEL["gunluk_sigara"], renk=renk)
    if no == 1:
        return g.kategorik(df["kilo_aldi"], renk)
    if no == 2:
        d = df.dropna(subset=["kilo_farki"])
        return g.kutu({ad: d.loc[d["birakti"] == ad, "kilo_farki"] for ad in ("Bıraktı", "Bırakmadı")},
                      NICEL["kilo_farki"], renk)
    if no == 3:
        return g.histogram(df["kilo_farki"].dropna(), NICEL["kilo_farki"], renk=renk)
    return g.oran_karsilastirma(df, "cinsiyet", "birakti", "Bıraktı", renk)


def sayfa_testler():
    st.header("Hipotez testleri")
    no = st.radio("Test", range(len(TESTLER)), format_func=lambda i: tema.TEST_KISA[i], horizontal=True)
    t = TESTLER[no]

    a, b, c = st.columns(3, vertical_alignment="bottom")
    alfa = a.radio("Anlamlılık düzeyi (α)", ist.ALFALAR, index=1, format_func=tr, horizontal=True)
    aykiri = esit = False
    if no == 2:
        esit = b.radio("Varyans varsayımı", [False, True], horizontal=True,
                       format_func=lambda v: "Eşit (pooled)" if v else "Welch")
    if no in (0, 2, 3):
        aykiri = c.checkbox("Aykırı değerleri çıkar", help="1,5·IQR kuralı dışındaki değerler çıkarılır.")
    cikti = t.hesapla(df, aykiri_cikar=aykiri, esit_varyans=esit)
    s = cikti.sonuc
    ret = s.ret_p(alfa)

    tema.test_karosu(no, f"1. Araştırma sorusu: {t.ad}", t.soru)

    sol, sag = st.columns(2)
    with sol.container(key="kutu_hipotez", height="stretch"):
        st.subheader("2-3. Hipotezler ve yön")
        h0, h1 = (h.replace("μ_d", r"$\mu_d$") for h in (t.h0, t.h1))
        st.markdown(f"- **H₀:** {h0}\n- **H₁:** {h1}\n- **Yön:** {YON_ADI[t.yon]}")
    with sag.container(key="kutu_gerekce", height="stretch"):
        st.subheader("4. Test seçiminin gerekçesi")
        st.write(t.gerekce)

    with st.container(key="kutu_varsayim"):
        st.subheader("5. Varsayımlar")
        for baslik, aciklama, uygun in cikti.varsayimlar:
            st.markdown(f"- {'✅' if uygun else '⚠️'} **{baslik}:** {aciklama}")
        st.pyplot(veri_grafigi(no))

    with st.container(key="kutu_hesap"):
        st.subheader("6-9. Hesaplama")
        st.latex(r"t = \frac{\bar{x}_1 - \bar{x}_2}{s_p \sqrt{1/n_1 + 1/n_2}}, \quad sd = n_1 + n_2 - 2"
                 if esit else t.formul)
        ara = {k: sayi(v) for k, v in s.ara.items()}
        if s.sd is not None:
            ara["Serbestlik derecesi"] = sayi(s.sd)
        st.table(pd.DataFrame([ara], index=["Değer"]))
        kritik = tr(s.kritik(alfa)[-1], 4)
        tema.sayi_karolari([
            (f"{s.harf} = {tr(s.istatistik, 4)}", "test istatistiği", "#412c99", "#ffffff"),
            (("±" if t.yon == "cift" else "") + kritik, f"kritik değer (α = {tr(alfa)})", "#412c99", "#ffffff"),
            (tr_p(s.p).removeprefix("= ").replace("<", "&lt;"), "p-değeri", "#412c99", "#ffffff"),
        ])
        st.pyplot(g.test_dagilimi(s, alfa))

    with st.container(key="kutu_karar"):
        st.subheader("10. Karar")
        x, y = st.columns(2)
        x.markdown(f"**Kritik değer yöntemi:** istatistik ret bölgesin{'de' if s.ret_kritik(alfa) else 'in dışında'} → "
                   f"H₀ {'reddedilir' if s.ret_kritik(alfa) else 'reddedilemez'}")
        y.markdown(f"**p-değeri yöntemi:** p {tr_p(s.p)} {'<' if ret else '≥'} {tr(alfa)} → "
                   f"H₀ {'reddedilir' if ret else 'reddedilemez'}")

    st.subheader("11. Yorum")
    tema.yorum_karosu(no, f"H₀ {'reddedilir' if ret else 'reddedilemez'}", t.yorum(s, ret))

    with st.container(key="kutu_alfa"):
        st.subheader("Farklı α düzeylerinde karar")
        st.table(alfa_tablosu(s))
        st.write(alfa_aciklamasi(s))

    with st.container(key="kutu_dogrulama"):
        st.subheader("Hazır kütüphane ile doğrulama")
        ki, kp = cikti.kutuphane
        st.table(pd.DataFrame({
            "Test istatistiği": [f"{s.istatistik:.8f}", f"{ki:.8f}"],
            "p-değeri": [f"{s.p:.6e}", f"{kp:.6e}"],
        }, index=["Kendi formülümüz", cikti.kutuphane_adi]))


def alfa_tablosu(s):
    return pd.DataFrame([{
        "α": tr(a),
        "Kritik değer": " ve ".join(tr(k, 4) for k in s.kritik(a)),
        "Test istatistiği": tr(s.istatistik, 4),
        "p-değeri": tr_p(s.p).removeprefix("= "),
        "Karar": "H₀ reddedilir" if s.ret_p(a) else "H₀ reddedilemez",
    } for a in ist.ALFALAR]).set_index("α")


def sayfa_karsilastirma():
    st.header("Karşılaştırmalı analiz")
    st.write("Beş testin 0,01, 0,05 ve 0,10 anlamlılık düzeylerindeki kararları. Bağımsız t-testi Welch "
             "yöntemiyle hesaplanmıştır.")
    satirlar = []
    sonuclar = [t.hesapla(df).sonuc for t in TESTLER]
    for t, s in zip(TESTLER, sonuclar):
        satirlar.append({
            "Test": t.ad, "Yön": YON_ADI[t.yon],
            "İstatistik": f"{s.harf} = {tr(s.istatistik, 3)}",
            "p-değeri": tr_p(s.p).removeprefix("= "),
            **{f"α = {tr(a)}": "H₀ reddedilir" if s.ret_p(a) else "H₀ reddedilemez" for a in ist.ALFALAR},
        })
    with st.container(key="kutu_karsilastirma"):
        st.table(pd.DataFrame(satirlar).set_index("Test"))
    for no, (t, s) in enumerate(zip(TESTLER, sonuclar)):
        tema.yorum_karosu(no, t.ad, alfa_aciklamasi(s))


SAYFALAR = {
    "Veri seti": sayfa_veri,
    "Betimsel istatistikler": sayfa_betimsel,
    "Hipotez testleri": sayfa_testler,
    "Karşılaştırmalı analiz": sayfa_karsilastirma,
}
tema.ust_baslik("Sigara ve kilo", f"NHEFS, {len(df)} kişi")
SAYFALAR[st.radio("Sayfa", list(SAYFALAR), horizontal=True, label_visibility="collapsed")]()
