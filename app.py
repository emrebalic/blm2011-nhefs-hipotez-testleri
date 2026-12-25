"""Proje arayüzü. Çalıştırmak için: streamlit run app.py"""
import pandas as pd
import streamlit as st

import grafikler as g
import istatistik as ist
from testler import TESTLER, YON_ADI, alfa_aciklamasi, tr, tr_p
from veri import KATEGORIK, NICEL, ham_veri, hazir_veri

KAGGLE = "https://www.kaggle.com/datasets/xlemonadex/smoking-cessation-and-10-year-weight-change"

st.set_page_config(page_title="NHEFS Hipotez Testleri", layout="wide")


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
    a, b, c, d = st.columns(4)
    a.metric("Gözlem", len(ham))
    b.metric("Değişken", ham.shape[1])
    c.metric("Analizde kullanılan sütun", 9)
    d.metric("1982 kilosu eksik", int(df["kilo_1982"].isna().sum()))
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
    st.dataframe(pd.DataFrame(tablo).map(sayi), height=565)

    st.subheader("Kovaryans matrisi")
    tam = df[list(NICEL)].dropna()
    st.dataframe(pd.DataFrame(
        {NICEL[a]: {NICEL[b]: tr(ist.kovaryans(tam[a].tolist(), tam[b].tolist())) for b in NICEL}
         for a in NICEL}))
    st.caption(f"Tüm değerleri tam olan {len(tam)} kişi üzerinden. Artı işaret iki değişkenin birlikte "
               "arttığını, eksi işaret biri artarken diğerinin azaldığını gösterir.")

    st.subheader("Nicel değişkenler")
    s = st.selectbox("Değişken", list(NICEL), format_func=NICEL.get)
    x = df[s].dropna().tolist()
    st.pyplot(g.histogram(x, NICEL[s]), width=700)
    st.pyplot(g.kutu({"": x}, NICEL[s]), width=700)
    st.info(dagilim_yorumu(x))

    st.subheader("Kategorik değişkenler")
    k = st.selectbox("Kategorik değişken", list(KATEGORIK), format_func=KATEGORIK.get)
    st.pyplot(g.kategorik(df[k]), width=700)


def veri_grafigi(no):
    if no == 0:
        return g.histogram(df["gunluk_sigara"], NICEL["gunluk_sigara"])
    if no == 1:
        return g.kategorik(df["kilo_aldi"])
    if no == 2:
        d = df.dropna(subset=["kilo_farki"])
        return g.kutu({ad: d.loc[d["birakti"] == ad, "kilo_farki"] for ad in ("Bıraktı", "Bırakmadı")},
                      NICEL["kilo_farki"])
    if no == 3:
        return g.histogram(df["kilo_farki"].dropna(), NICEL["kilo_farki"])
    return g.oran_karsilastirma(df, "cinsiyet", "birakti", "Bıraktı")


def sayfa_testler():
    st.header("Hipotez testleri")
    no = st.selectbox("Test", range(len(TESTLER)), format_func=lambda i: f"{i + 1}. {TESTLER[i].ad}")
    t = TESTLER[no]

    a, b, c = st.columns(3)
    alfa = a.radio("Anlamlılık düzeyi (α)", ist.ALFALAR, index=1, format_func=tr, horizontal=True)
    aykiri = esit = False
    if no in (0, 2, 3):
        aykiri = b.checkbox("Aykırı değerleri çıkar", help="1,5·IQR kuralı dışındaki değerler çıkarılır.")
    if no == 2:
        esit = c.radio("Varyans varsayımı", [False, True], horizontal=True,
                       format_func=lambda v: "Eşit (pooled)" if v else "Eşit değil (Welch)")
    cikti = t.hesapla(df, aykiri_cikar=aykiri, esit_varyans=esit)
    s = cikti.sonuc
    ret = s.ret_p(alfa)

    st.subheader("1. Araştırma sorusu")
    st.write(t.soru)
    st.subheader("2-3. Hipotezler ve yön")
    st.markdown(f"- **H₀:** {t.h0}\n- **H₁:** {t.h1}\n- **Yön:** {YON_ADI[t.yon]}")
    st.subheader("4. Test seçiminin gerekçesi")
    st.write(t.gerekce)

    st.subheader("5. Varsayımlar")
    for baslik, aciklama, uygun in cikti.varsayimlar:
        st.markdown(f"- {'✅' if uygun else '⚠️'} **{baslik}:** {aciklama}")
    st.pyplot(veri_grafigi(no), width=700)

    st.subheader("6-9. Hesaplama")
    formul = t.formul
    if esit:
        formul = r"t = \frac{\bar{x}_1 - \bar{x}_2}{s_p \sqrt{1/n_1 + 1/n_2}}, \quad sd = n_1 + n_2 - 2"
    st.latex(formul)
    ara = {k: sayi(v) for k, v in s.ara.items()}
    if s.sd is not None:
        ara["Serbestlik derecesi"] = sayi(s.sd)
    sonuc = {
        "Test istatistiği": f"{s.harf} = {tr(s.istatistik, 4)}",
        f"Kritik değer (α = {tr(alfa)})": " ve ".join(tr(k, 4) for k in s.kritik(alfa)),
        "p-değeri": tr_p(s.p).removeprefix("= "),
    }
    sol, sag = st.columns(2)
    sol.table(pd.Series(ara, name="Ara değerler"))
    sag.table(pd.Series(sonuc, name="Sonuç"))
    st.pyplot(g.test_dagilimi(s, alfa), width=760)

    st.subheader("10. Karar")
    x, y = st.columns(2)
    x.markdown(f"**Kritik değer yöntemi:** istatistik ret bölgesin{'de' if s.ret_kritik(alfa) else 'in dışında'} → "
               f"H₀ {'reddedilir' if s.ret_kritik(alfa) else 'reddedilemez'}")
    y.markdown(f"**p-değeri yöntemi:** p {tr_p(s.p)} {'<' if ret else '≥'} {tr(alfa)} → "
               f"H₀ {'reddedilir' if ret else 'reddedilemez'}")

    st.subheader("11. Yorum")
    (st.success if ret else st.warning)(t.yorum(s, ret))

    st.subheader("Farklı α düzeylerinde karar")
    st.table(alfa_tablosu(s))
    st.write(alfa_aciklamasi(s))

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
    st.table(pd.DataFrame(satirlar).set_index("Test"))
    for t, s in zip(TESTLER, sonuclar):
        st.markdown(f"**{t.ad}.** {alfa_aciklamasi(s)}")


SAYFALAR = {
    "Veri seti": sayfa_veri,
    "Betimsel istatistikler": sayfa_betimsel,
    "Hipotez testleri": sayfa_testler,
    "Karşılaştırmalı analiz": sayfa_karsilastirma,
}
st.sidebar.title("NHEFS")
st.sidebar.caption("Sigarayı bırakma ve kilo değişimi")
SAYFALAR[st.sidebar.radio("Sayfa", list(SAYFALAR))]()
