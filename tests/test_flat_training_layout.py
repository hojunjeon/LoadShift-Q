from pathlib import Path
from loadshift_q.training_gate import write_json,lineage_runs,descends,newest_same_stage_run,session_name


def test_flat_restarts_preserve_lineage_and_correct_breaks_the_certificate(tmp_path):
    root=tmp_path/'delivery';base=root/'session';base.mkdir(parents=True)
    write_json(base/'manifest.json',dict(operation='train'))
    previous=base
    for name,operation in [('continue-s1-u500-1','continue'),('continue-s1-u510-2','continue'),('correct-s1-u520-3','correct')]:
        child=root/name;child.mkdir()
        write_json(child/'manifest.json',dict(operation=operation,source_run=str(previous),session_id='session'))
        assert lineage_runs(child)[-1]==base
        assert session_name(child)=='session'
        assert descends(base,child,operation)==(operation=='continue')
        previous=child
    assert newest_same_stage_run(base)==(previous,False)


def test_parent_cycle_cannot_hang_recovery(tmp_path):
    a=tmp_path/'continue-1';b=tmp_path/'continue-2';a.mkdir();b.mkdir()
    write_json(a/'manifest.json',dict(operation='continue',source_run=str(b)))
    write_json(b/'manifest.json',dict(operation='continue',source_run=str(a)))
    assert lineage_runs(a)==[a,b]
    assert not descends(tmp_path/'unrelated',a,'continue')
