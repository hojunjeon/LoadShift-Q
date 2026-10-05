"""Evaluation routing only: fixture bytes/attestations are not real video or a promotion certificate."""
import hashlib,json,tempfile,importlib.util
from pathlib import Path


def check(module):
    with tempfile.TemporaryDirectory() as directory:
        folder=Path(directory);video=folder/'fixture.mp4';video.write_bytes(b'unit fixture');series=folder/'series.json';series.write_text('[]')
        def case(numeric,visual):
            trials=[dict(seed=i+1,round=i,scenario={'level':0,'seed':i+1},success=numeric,fall=False,cargo_loss=False,
                final_distance=.1,max_tilt_deg=0.,duration_s=2.,video=str(video),video_sha256=module.digest(video)) for i in range(2)]
            report=dict(checkpoint_sha256='policy-fixture',trials=trials)
            report['evaluation_sha256']=hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()
            review=dict(checkpoint_sha256=report['checkpoint_sha256'],evaluation_sha256=report['evaluation_sha256'],verdict=visual,reviewer='unit reviewer',evidence=['unit source'])
            return report,review
        def adjudicate(report,review,gate,kind='criterion_invalid',conclusion='pass'):
            review['adjudication']=dict(checkpoint_sha256=report['checkpoint_sha256'],evaluation_sha256=report['evaluation_sha256'],gates_reviewed=['numeric','visual'],
                numeric_analysis='Inspected fixture metric and its definition',visual_analysis='Inspected fixture visual judgment independently',reason='Fixture evaluator error; actual task confirmed',evidence=['unit trace'],actual_goal_met=True,confirmed_actual_failures=[],conclusion=conclusion,
                issues=[dict(gate=gate,kind=kind,condition='fixture disputed condition',finding='Wrong proxy or measurement',correction='Use verified original task definition/measurement',evidence=['unit source'])])
        r,v=case(True,'pass');assert module.combined_gate(r,v)
        for numeric,visual,opposing in ((False,'pass','numeric'),(True,'fail','visual')):
            r,v=case(numeric,visual);a=module.gate_assessment(r,v)
            assert not a['passed'] and a['requires_adjudication'] and a['state']=='disagreement'
            adjudicate(r,v,opposing);assert module.combined_gate(r,v)
            v['adjudication']['issues'][0]['correction']='';assert not module.combined_gate(r,v)
            adjudicate(r,v,opposing);v['adjudication']['confirmed_actual_failures']=['Actual payload loss'];assert not module.combined_gate(r,v)
            adjudicate(r,v,opposing);v['adjudication']['evaluation_sha256']='another-evaluation';assert not module.combined_gate(r,v)
            adjudicate(r,v,opposing,conclusion='fail');assert not module.combined_gate(r,v)
        r,v=case(False,'fail');assert not module.combined_gate(r,v)
        r,v=case(True,'pending');assert not module.combined_gate(r,v)
        r,v=case(True,'pass');adjudicate(r,v,'visual',conclusion='fail');assert not module.combined_gate(r,v)
        r,v=case(False,'pass');adjudicate(r,v,'numeric');video.write_bytes(b'corrupted');assert not module.combined_gate(r,v);video.write_bytes(b'unit fixture')
        # Promotion scope/lineage still applies, but disputed raw stop flags cannot secretly reimpose AND.
        r,v=case(False,'pass')
        for t in r['trials']:t.update(docking_required=True,docking_verified=False,recording={'complete':True},timeseries=str(series),timeseries_sha256=module.digest(series))
        r.update(schema=module.SCHEMA,baseline=False,smoke=False,evidence_scope=module.FULL_SWEEP,gate_scope=module.FULL_SWEEP,freeze_sha256='fixture',completed_updates=500,level=0)
        r.pop('evaluation_sha256');r['evaluation_sha256']=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();v['evaluation_sha256']=r['evaluation_sha256'];adjudicate(r,v,'numeric')
        assert module.promotion_gate(r,v)
        r['completed_updates']=501;r.pop('evaluation_sha256');r['evaluation_sha256']=hashlib.sha256(json.dumps(r,sort_keys=True).encode()).hexdigest();v['evaluation_sha256']=r['evaluation_sha256'];adjudicate(r,v,'numeric');assert not module.promotion_gate(r,v)


def test_two_independent_gates_require_grounded_adjudication_not_and_or():
    from loadshift_q import training_gate
    check(training_gate)


if __name__=='__main__':
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    if len(sys.argv)>1:
        spec=importlib.util.spec_from_file_location('candidate',sys.argv[1]);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    else:
        from loadshift_q import training_gate as module
    check(module);print('Cross-gate adjudication check PASS')
