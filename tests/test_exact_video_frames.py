"""Reproduce the MoviePy end-boundary defect without a simulator or GPU."""
import math
import runpy
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest
from moviepy.editor import ImageSequenceClip


@pytest.fixture(scope="module")
def workflow():
    return runpy.run_path(str(Path(__file__).resolve().parents[1]/"scripts/delivery_workflow.py"))


def test_fractional_duration_preserves_native_frame_count(workflow,tmp_path):
    frames=[np.full((16,16,3),i%256,np.uint8) for i in range(253)]
    old=ImageSequenceClip(frames,fps=25)
    assert len(list(old.iter_frames(fps=25)))==254, "reproduce the installed MoviePy defect"
    clip=workflow["exact_image_sequence_clip"](frames,25)
    assert len(list(clip.iter_frames(fps=25)))==253
    target=tmp_path/"exact.mp4"
    clip.write_videofile(str(target),codec="libx264",audio=False,logger=None)
    reader=imageio.get_reader(target)
    try:assert reader.count_frames()==253
    finally:reader.close();clip.close();old.close()


def test_exact_duration_keeps_all_possible_mission_lengths():
    for count in range(1,4501):
        assert len(np.arange(0,math.nextafter(count/25,0.),1/25))==count


def test_exact_encoder_does_not_accept_invalid_source(workflow):
    frame=np.zeros((16,16,3),np.uint8)
    for frames,fps in (([],25),([frame],0),([frame],float("nan"))):
        with pytest.raises(ValueError):workflow["exact_image_sequence_clip"](frames,fps)
