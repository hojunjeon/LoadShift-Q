from pathlib import Path
import importlib.util
import pytest

spec=importlib.util.spec_from_file_location('video_review',Path(__file__).resolve().parents[1]/'scripts/video_review.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_every_native_frame_is_covered_once_including_partial_last_page():
    for count in (1,47,48,49,225,1050):
        ranges=module.frame_pages(count)
        assert [frame for start,end in ranges for frame in range(start,end)]==list(range(count))
    with pytest.raises(ValueError):module.frame_pages(0)


def test_completed_playback_needs_no_seek_no_drop_and_real_elapsed_time():
    clip=dict(id='trial-0-raw',sha256='source',frames=225,duration_s=9.)
    receipt=dict(clip_id='trial-0-raw',source_sha256='source',event='ended',seeks=0,dropped_frames=0,presented_frames=225,started_at_s=0.,media_time_s=9.,wall_elapsed_s=9.1)
    assert module.playback_complete(clip,receipt)
    for changed in ({'seeks':1},{'dropped_frames':1},{'presented_frames':12},{'source_sha256':'wrong'},{'wall_elapsed_s':1.},{'media_time_s':8.},{'started_at_s':3.}):
        assert not module.playback_complete(clip,{**receipt,**changed})


def test_decode_and_playback_alone_cannot_replace_actual_visual_page_review():
    clip=dict(id='trial-0-raw',sha256='source',frames=225,duration_s=9.)
    receipt=dict(clip_id='trial-0-raw',source_sha256='source',event='ended',seeks=0,dropped_frames=0,presented_frames=225,started_at_s=0.,media_time_s=9.,wall_elapsed_s=9.1)
    packet={'clips':[clip],'pages':[{'id':'page0'},{'id':'page1'}]}
    notes={'reviewer':'operator','observations':{'trial0':'actual reviewed content'},'viewed_pages':['page0','page1']}
    assert module.review_complete(packet,notes,[receipt])[0]
    assert not module.review_complete(packet,{**notes,'viewed_pages':['page0']},[receipt])[0]
    assert not module.review_complete(packet,{**notes,'viewed_pages':['page0','page1','page1']},[receipt])[0]
    assert not module.review_complete(packet,{**notes,'observations':{}},[receipt])[0]
    assert not module.review_complete(packet,notes,[{**receipt,'source_sha256':'another-policy'}])[0]


def test_prepare_preserves_source_bytes_and_covers_partial_final_video_page(tmp_path,monkeypatch):
    cv2=pytest.importorskip('cv2');np=pytest.importorskip('numpy')
    base=tmp_path/'model_500/full-sweep';base.mkdir(parents=True);video=base/'raw.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),25.,(1280,720));assert writer.isOpened()
    for n in range(49):
        frame=np.zeros((720,1280,3),dtype=np.uint8);frame[100:140,100+n:140+n]=[0,0,220];writer.write(frame)
    writer.release();original=video.read_bytes()
    module.write_json(base/'rows.json',[]);module.write_json(base/'READY.json',{'complete':True})
    module.write_json(base/'evaluation.json',dict(checkpoint_sha256='checkpoint',evaluation_sha256='evaluation',trials=[dict(raw_video='raw.mp4',video='raw.mp4',timeseries='rows.json',recording={'frames_in_video':49},success=False,scenario={'level':0})]))
    monkeypatch.setattr(module,'verify_frozen_evidence',lambda *_:(True,''))
    out=base.parent/'operator-review/audit';module.prepare(base,out);p=module.read_json(out/'packet.json')
    assert video.read_bytes()==original
    assert p['total_frames']==98 and len(p['pages'])==4
    assert [(r['start_frame'],r['end_frame_exclusive']) for r in p['pages']]==[(0,48),(48,49)]*2
    with pytest.raises(ValueError):module.prepare(base,out)
