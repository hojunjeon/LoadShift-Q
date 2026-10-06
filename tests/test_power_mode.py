import pytest

from loadshift_q.power_mode import check, resolve


def test_mode_names_and_aliases_select_the_measured_settings():
    assert resolve("고성능모드")["tile_workers"] == 14 and resolve("performance")["name"] == "고성능모드"
    assert resolve("저소음모드")["tile_workers"] == 6 and resolve("quiet")["name"] == "저소음모드"
    assert resolve("고성능모드")["num_envs"] == resolve("저소음모드")["num_envs"] == 12288
    with pytest.raises(ValueError):resolve("turbo")


def test_gpu_limit_check_detects_a_wrong_os_power_mode(monkeypatch):
    assert check(resolve("고성능모드"), limit=80.)["os_mode_matches"]
    assert not check(resolve("고성능모드"), limit=20.)["os_mode_matches"]
    assert check(resolve("저소음모드"), limit=20.)["os_mode_matches"]
    assert not check(resolve("저소음모드"), limit=80.)["os_mode_matches"]
    monkeypatch.setattr("loadshift_q.power_mode.gpu_power_limit_w", lambda: None)
    assert not check(resolve("고성능모드"))["os_mode_matches"]
