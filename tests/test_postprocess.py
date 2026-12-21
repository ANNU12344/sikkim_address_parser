from app.postprocess import postprocess
from app.prompt import KEYS


def raw(**kw):
    return {k: None for k in KEYS} | kw


def test_empty_values_become_null_and_lists_dedupe():
    out, w = postprocess(raw(road="", locality=["Kitam", "Kitam", " "], unassigned=[]), "Kitam, Sikkim")
    assert out["road"] is None
    assert out["locality"] == ["Kitam"]
    assert out["unassigned"] is None
    assert w == []


def test_pincode_spaces_removed():
    out, _ = postprocess(raw(pincode="737 101"), "Gangtok 737 101")
    assert out["pincode"] == "737101"


def test_invalid_pincode_moved_to_unassigned():
    out, w = postprocess(raw(pincode="12345"), "Gangtok 12345")
    assert out["pincode"] is None
    assert out["unassigned"] == ["12345"]
    assert "invalid_pincode_moved_to_unassigned" in w


def test_state_is_deterministic():
    out, _ = postprocess(raw(state=None), "Gangtok, East Sikkim")
    assert out["state"] == "Sikkim"
    out, _ = postprocess(raw(state="Sikkim"), "Gangtok")
    assert out["state"] is None


def test_number_prefix_grounding():
    out, w = postprocess(raw(house_number="H No 12", quarter="Qtr No 9"), "H.No. 12, Quarter No 9")
    assert w == []


def test_invented_district_flagged():
    out, w = postprocess(raw(district="Gangtok"), "MG Marg, gtk")
    assert w == ["ungrounded:district"]
    out, w = postprocess(raw(district="Gangtok"), "MG Marg, gtk", drop_ungrounded=True)
    assert out["district"] is None


def test_devanagari_grounding():
    out, w = postprocess(raw(district="पूर्व सिक्किम"), "गंगटोक, पूर्व सिक्किम जिल्ला")
    assert w == []
