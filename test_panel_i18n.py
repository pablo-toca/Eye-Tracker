import re

import panel_bridge as PB
import panel_i18n as I


def fields(s):
    return sorted(re.findall(r"\{(\w+)\}", s))


def test_every_language_has_the_same_keys():
    es = set(I.STRINGS["es"])
    for code, d in I.STRINGS.items():
        assert set(d) == es, (code, sorted(es ^ set(d)))


def test_placeholders_match_between_languages():
    for k, v in I.STRINGS["es"].items():
        for code, d in I.STRINGS.items():
            assert fields(d[k]) == fields(v), (code, k)


def test_every_language_is_listed_and_nothing_is_empty():
    assert set(I.LANGS) == set(I.STRINGS)
    for d in I.STRINGS.values():
        assert all(isinstance(v, str) and v.strip() for v in d.values())


def test_settings_catalogue_is_translated():
    for s in PB.SPEC:
        assert f"spec.{s['key']}.label" in I.ES and f"spec.{s['key']}.help" in I.ES
    for s in PB.SWITCHES:
        assert f"sw.{s['key']}.label" in I.ES and f"sw.{s['key']}.help" in I.ES
    for g in ("blink", "scan", "cursor"):
        assert f"grp.{g}.title" in I.ES


def test_fallbacks_never_raise():
    assert I.tr("xx", "nav.home") == "Inicio"                 # idioma desconocido -> español
    assert I.tr("en", "no.such.key") == "no.such.key"          # clave desconocida -> la propia clave
    assert I.tr("en", "log.crash", code=3).endswith("Check the Log.") and "3" in I.tr("en", "log.crash", code=3)
    assert I.tr("en", "log.crash") .startswith("The tracker closed")   # falta un campo: no revienta


def test_detect_lang_returns_available_language(monkeypatch):
    monkeypatch.setattr(I.locale, "getlocale", lambda *a, **k: ("en_GB", "UTF-8"))
    assert I.detect_lang() == "en"
    monkeypatch.setattr(I.locale, "getlocale", lambda *a, **k: ("fr_FR", "UTF-8"))
    assert I.detect_lang() == "es"
    monkeypatch.setattr(I.locale, "getlocale", lambda *a, **k: (None, None))
    monkeypatch.setattr(I.locale, "getdefaultlocale", lambda *a, **k: ("es_ES", "cp1252"))
    assert I.detect_lang() == "es"
