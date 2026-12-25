"""Elle kodlanan formüller hazır kütüphanelerle aynı sonucu vermeli."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))
import istatistik as ist
from testler import TESTLER
from veri import NICEL, hazir_veri

DF = hazir_veri()


def test_veri_beklenen_boyutta():
    assert len(DF) == 1629
    assert DF["kilo_farki"].notna().sum() == 1566
    assert DF.drop(columns=["kilo_1982", "kilo_farki", "kilo_aldi"]).notna().all().all()


@pytest.mark.parametrize("sutun", NICEL)
def test_betimsel_numpy_ile_ayni(sutun):
    x = DF[sutun].dropna().to_numpy(float)
    b = ist.betimsel(x)
    assert b["Ortalama"] == pytest.approx(x.mean())
    assert b["Varyans"] == pytest.approx(x.var(ddof=1))
    assert [b["Q1"], b["Medyan"], b["Q3"]] == pytest.approx(np.percentile(x, [25, 50, 75]).tolist())


def test_kovaryans_numpy_ile_ayni():
    x, y = DF["kilo_1971"], DF["yas"]
    assert ist.kovaryans(x.tolist(), y.tolist()) == pytest.approx(np.cov(x, y)[0, 1])


@pytest.mark.parametrize("test", TESTLER, ids=lambda t: t.ad)
@pytest.mark.parametrize("aykiri", [False, True])
@pytest.mark.parametrize("esit", [False, True])
def test_istatistik_ve_p_kutuphane_ile_ayni(test, aykiri, esit):
    c = test.hesapla(DF, aykiri_cikar=aykiri, esit_varyans=esit)
    assert c.sonuc.istatistik == pytest.approx(c.kutuphane[0], rel=1e-9)
    assert c.sonuc.p == pytest.approx(c.kutuphane[1], rel=1e-6)


@pytest.mark.parametrize("yon", ["cift", "sag", "sol"])
@pytest.mark.parametrize("deger", [-2.8, -1.8, -0.3, 0.3, 1.8, 2.8])
@pytest.mark.parametrize("alfa", ist.ALFALAR)
def test_iki_karar_yontemi_ayni_sonucu_verir(yon, deger, alfa):
    for sd in (None, 25):
        s = ist.Sonuc(deger, yon, sd)
        assert s.ret_kritik(alfa) == s.ret_p(alfa)


def test_sol_kuyruk_scipy_ile_ayni():
    x = [4.1, 5.0, 3.7, 4.4, 4.9, 3.9]
    s, k = ist.tek_orneklem_t(x, 5, "sol"), stats.ttest_1samp(x, 5, alternative="less")
    assert (s.istatistik, s.p) == pytest.approx((k.statistic, k.pvalue))


def test_hem_tek_hem_cift_yonlu_test_var():
    yonler = {t.yon for t in TESTLER}
    assert "cift" in yonler and yonler & {"sag", "sol"}
