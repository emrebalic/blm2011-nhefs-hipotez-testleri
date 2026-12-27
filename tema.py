"""Arayüzün görünümü: renkler, CSS ve karolar."""
from urllib.parse import quote

import streamlit as st

KOYU = "#1d0a5a"

# Her testin kendi rengi, üstündeki yazı rengi ve kısa adı
TEST_RENK = [("#ff86d3", KOYU), ("#a9f75a", KOYU), ("#ff9838", KOYU), ("#5adcf7", KOYU), ("#ffe935", KOYU)]
TEST_KISA = ["1. Tek örneklem t", "2. Tek oran z", "3. Bağımsız t", "4. Bağımlı t", "5. İki oran z"]

# Karoların köşesindeki şekiller testi anlatır
SEKIL = [
    # tek ortalama: bir çan eğrisi
    '<path d="M4 84C34 84 34 18 50 18s16 66 46 66"/>',
    # tek oran: bir dilimi dolu daire
    '<circle cx="50" cy="50" r="38"/><path fill="#fff" stroke="none" d="M50 50V12A38 38 0 1 1 17 69z"/>',
    # iki ayrı grup: iki çan eğrisi
    '<path d="M0 84C20 84 20 34 32 34s12 50 32 50"/><path d="M36 84C56 84 56 14 68 14s12 70 32 70"/>',
    # aynı kişinin iki ölçümü: bağlı iki nokta
    '<path d="M22 74L78 26"/><circle fill="#fff" stroke="none" cx="20" cy="76" r="15"/><circle fill="#fff" stroke="none" cx="80" cy="24" r="15"/>',
    # iki oran: iki çubuk
    '<path fill="#fff" stroke="none" d="M14 92V52h28v40zM56 92V20h28v72z"/>',
]

CSS = """<style>
[data-testid="stHeader"]{background:transparent}
[data-testid="stMainBlockContainer"]{max-width:1180px;padding-top:2.6rem}
h1,h2,h3{letter-spacing:-.01em}
h2{font-weight:900!important;font-size:34px!important}
h3{font-weight:800!important;font-size:21px!important}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:#cdc2f5;opacity:1}

.ust{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.ust b{font-size:clamp(32px,5vw,50px);line-height:1;font-weight:900;letter-spacing:-.02em}
.hap{background:#fff;color:#1d0a5a;font-weight:700;padding:10px 18px;border-radius:14px;white-space:nowrap}

/* Seçim düğmeleri: lavanta kutu, seçili olan beyaz */
[data-testid="stRadio"] [role="radiogroup"]{display:inline-flex;flex-wrap:wrap;gap:4px;padding:4px;border-radius:18px;background:#c5b3ff}
[data-testid="stRadio"] [role="radiogroup"] label{margin:0;padding:8px 16px;border-radius:14px;cursor:pointer}
[data-testid="stRadio"] label[data-baseweb="radio"]>div:first-child,
[data-testid="stRadio"] [role="radiogroup"] label div:has(+[data-testid="stMarkdownContainer"]){display:none}
[data-testid="stRadio"] [role="radiogroup"] label *{color:#1d0a5a;font-weight:700}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:checked){background:#fff}
[data-testid="stRadio"] [role="radiogroup"] label:has(input:focus-visible){outline:3px solid #ffe935;outline-offset:1px}
[data-testid="stCheckbox"] label>div:has(+[data-testid="stWidgetLabel"]){border:2px solid #c5b3ff}

/* Bölüm kutuları */
[class*="st-key-kutu_"]{background:#2f1b7d;border-radius:26px;padding:20px 24px}
[data-testid="stSelectbox"] [data-baseweb="select"]>div{background:#412c99;border-radius:14px;font-weight:600}
[data-testid="stTable"] table{border-collapse:collapse}
[data-testid="stTable"] th,[data-testid="stTable"] td{border-color:#46329f!important}
[data-testid="stTable"] thead th{color:#cdc2f5!important}
[data-testid="stTable"] tbody th{color:#fff!important;font-weight:600}
[data-testid="stExpander"] details{border-color:#46329f;border-radius:18px}

/* Karolar */
.karolar{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.karo{position:relative;isolation:isolate;overflow:hidden;border-radius:26px;padding:18px 20px;background:var(--c);color:var(--f)}
.karo small{display:block;font-size:15px;font-weight:600;line-height:1.3}
.karo .buyuk{display:block;font-size:36px;line-height:1.1;font-weight:900;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.karo .ad{display:block;font-size:17px;font-weight:700;padding-right:150px}
.karo .soru{display:block;font-size:clamp(22px,2.6vw,30px);line-height:1.15;font-weight:900;letter-spacing:-.01em;margin-top:8px;padding-right:150px;max-width:26em}
.karo p{margin:6px 0 0;font-size:16px;line-height:1.45;font-weight:600;padding-right:110px}
.karo .sekil{position:absolute;z-index:-1;right:6px;bottom:-10px;width:130px;height:130px;background-size:contain;background-repeat:no-repeat}
.karo.az .sekil{width:92px;height:92px;bottom:-6px}
.karar .buyuk{font-size:28px}
@media(max-width:640px){.karo .ad,.karo .soru,.karo p{padding-right:0}.karo .sekil{opacity:.45}}
</style>"""


def uygula():
    st.html(CSS)


def ust_baslik(baslik, bilgi):
    st.html(f'<div class="ust"><b>{baslik}</b><span class="hap">{bilgi}</span></div>')


def _karo(icerik, renk, yazi, sinif="", sekil=""):
    # st.html, SVG etiketlerini sildiği için şekil arka plan resmi olarak verilir
    if sekil:
        svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100" fill="none" stroke="#fff" '
               f'stroke-width="12" stroke-linecap="round" stroke-linejoin="round">{sekil}</svg>')
        icerik += f"<span class=\"sekil\" style=\"background-image:url('data:image/svg+xml,{quote(svg)}')\"></span>"
    return f'<div class="karo {sinif}" style="--c:{renk};--f:{yazi}">{icerik}</div>'


def sayi_karolari(satirlar):
    """satirlar: [(büyük değer, açıklama, renk, yazı rengi)]"""
    st.html('<div class="karolar">' + "".join(
        _karo(f'<span class="buyuk">{d}</span><small>{a}</small>', r, y) for d, a, r, y in satirlar) + "</div>")


def test_karosu(no, ad, soru):
    st.html(_karo(f'<span class="ad">{ad}</span><span class="soru">{soru}</span>',
                  *TEST_RENK[no], sekil=SEKIL[no]))


def yorum_karosu(no, baslik, metin, sinif=""):
    st.html(_karo(f'<span class="buyuk">{baslik}</span><p>{metin}</p>',
                  *TEST_RENK[no], sinif=f"az karar {sinif}", sekil=SEKIL[no]))
