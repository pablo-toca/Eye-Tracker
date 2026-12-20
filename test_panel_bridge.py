import json
import os

import panel_bridge as PB


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_clamp_and_unknown():
    assert PB.clamp("scan_step_s", 99) == 1.5
    assert PB.clamp("scan_step_s", -1) == 0.2
    assert PB.clamp("nope", 1) is None
    assert PB.clamp("gain", "abc") is None
    assert PB.clamp("gain", float("nan")) is None
    assert PB.clamp("magnet", 0) is False and PB.clamp("magnet", 1) is True


def test_validate_keeps_gap_between_eye_thresholds():
    v = PB.validate({"openness_closed": 0.80, "openness_open": 0.60})
    assert v["openness_open"] >= v["openness_closed"] + PB.MIN_GAP - 1e-9
    v = PB.validate({"openness_closed": 0.80, "openness_open": 0.60}, prefer="openness_open")
    assert v["openness_open"] == 0.60 and v["openness_closed"] <= 0.55 + 1e-9
    assert PB.validate({"zzz": 1, "gain": 1.2}) == {"gain": 1.2}


def test_settings_store_roundtrip_and_coupling(tmp_path):
    st = PB.SettingsStore(str(tmp_path))
    assert st.set("openness_closed", 0.68, current={"openness_open": 0.75})
    assert st.values["openness_closed"] == 0.68
    assert st.values["openness_open"] >= 0.73          # el otro se mueve para dejar hueco
    assert not st.set("nope", 3)
    st.extra["camera"] = 1
    assert st.save()
    st2 = PB.SettingsStore(str(tmp_path))
    st2.load()
    assert st2.values == st.values and st2.extra == {"camera": 1}
    st2.reset()
    assert st2.values == {}


def test_settings_store_survives_corrupt_file(tmp_path):
    (tmp_path / PB.SETTINGS_FILE).write_text("{ esto no es json", encoding="utf-8")
    st = PB.SettingsStore(str(tmp_path))
    assert st.load() == {}


def test_commands_reach_tracker_once(tmp_path):
    clk = Clock()
    panel = PB.PanelSide(str(tmp_path))
    panel.start_session({"gain": 1.1})
    trk = PB.TrackerSide(str(tmp_path), clock=clk)
    cmds, vals = trk.poll(force=True)
    assert cmds == [] and vals == {"gain": 1.1}
    panel.send("calibrate")
    panel.send("pause")
    assert not panel.send("format_disk")
    cmds, vals = trk.poll(force=True)
    assert cmds == ["calibrate", "pause"] and vals is None
    cmds, vals = trk.poll(force=True)
    assert cmds == [] and vals is None                 # no se repiten


def test_old_commands_are_ignored_on_tracker_start(tmp_path):
    panel = PB.PanelSide(str(tmp_path))
    panel.start_session()
    panel.send("quit")                                   # orden vieja de una sesion anterior
    trk = PB.TrackerSide(str(tmp_path))
    assert trk.poll(force=True)[0] == []


def test_values_update_and_clamp(tmp_path):
    panel = PB.PanelSide(str(tmp_path))
    panel.start_session()
    trk = PB.TrackerSide(str(tmp_path))
    trk.poll(force=True)
    panel.set_values({"scan_home_s": 5.0, "magnet": 0, "bogus": 3})
    _, vals = trk.poll(force=True)
    assert vals == {"scan_home_s": 2.0, "magnet": False}
    assert not panel.set_values({"bogus": 1})


def test_poll_is_throttled(tmp_path):
    clk = Clock()
    panel = PB.PanelSide(str(tmp_path))
    panel.start_session()
    trk = PB.TrackerSide(str(tmp_path), poll_period=0.5, clock=clk)
    trk.poll()
    panel.send("pause")
    assert trk.poll() == ([], None)                      # demasiado pronto
    clk.t += 0.6
    assert trk.poll()[0] == ["pause"]


def test_status_publish_and_staleness(tmp_path):
    clk = Clock()
    panel = PB.PanelSide(str(tmp_path))
    trk = PB.TrackerSide(str(tmp_path), period=0.25, clock=clk)
    assert panel.status() is None
    assert trk.publish({"fps": 29.5, "state": "running"})
    assert not trk.publish({"fps": 1})                   # limitado por periodo
    st = panel.status(now=clk.t + 1)
    assert st["fps"] == 29.5 and st["pid"] == os.getpid()
    assert panel.status(now=clk.t + 10) is None          # viejo = tracker parado
    trk.close()
    assert panel.status(now=clk.t) is None


def test_start_session_clears_old_status(tmp_path):
    trk = PB.TrackerSide(str(tmp_path))
    trk.publish({"x": 1}, force=True)
    PB.PanelSide(str(tmp_path)).start_session()
    assert not os.path.exists(os.path.join(str(tmp_path), PB.STATUS_FILE))


def test_spec_is_consistent():
    keys = [s["key"] for s in PB.SPEC] + PB.SWITCH_KEYS
    assert len(keys) == len(set(keys))
    for s in PB.SPEC:
        assert s["min"] < s["max"] and s["step"] > 0
        assert s["group"] in ("blink", "scan", "cursor")
