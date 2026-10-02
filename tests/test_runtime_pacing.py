import pytest
from loadshift_q.runtime_pacing import GpuPacer,time


def test_quiet_pause_halves_short_work_duty_without_changing_work(monkeypatch):
    pauses=[];monkeypatch.setattr(time,'monotonic',lambda:10.2);monkeypatch.setattr(time,'sleep',pauses.append)
    assert GpuPacer(dict(mode='quiet',gpu_duty_cycle=.5)).pause(10.)==pytest.approx(.2)
    assert pauses==pytest.approx([.2])
    assert GpuPacer(dict(mode='normal',gpu_duty_cycle=1.)).pause(10.)==0
    assert len(pauses)==1
    assert GpuPacer(dict(mode='quiet',gpu_duty_cycle=.5)).pause(0.)==1.  # responsiveness ceiling
    for value in (0,1.1,float('nan'),True):
        with pytest.raises(ValueError):GpuPacer(dict(mode='quiet',gpu_duty_cycle=value))
