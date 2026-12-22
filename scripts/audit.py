from pathlib import Path
import json,hashlib,collections,base64,io,os
import numpy as np
from PIL import Image
from mcap.reader import make_reader
ROOT=Path(__file__).resolve().parents[1]
SRC=Path(os.environ.get('R1ARM_MCAP_DIR',str(ROOT/'data/raw')))
if not SRC.is_dir() or not list(SRC.glob('*.mcap')):raise FileNotFoundError('Set R1ARM_MCAP_DIR to the source MCAP directory')
(ROOT/'reports/runs').mkdir(parents=True,exist_ok=True)
reports=[]
for path in sorted(SRC.glob('*.mcap')):
    frames=[];meta=None;counts=collections.Counter();timing=[];cam_age=[];max_diff=0.;max_alias=0.;max_state=0.;segments=set()
    with path.open('rb') as f:
        for _,c,m in make_reader(f).iter_messages(topics=['/episode/meta','/whole_body/frame']):
            p=json.loads(m.data)
            if c.topic=='/episode/meta':meta=p;continue
            s=p['states'];a=p['actions'];state=np.asarray(s['joint_state']);action=np.asarray(a['action'])
            assert state.shape==action.shape==(8,) and np.isfinite(state).all() and np.isfinite(action).all()
            assert p['sample_time_ns']==m.log_time
            assert p['idx']==len(frames)
            max_alias=max(max_alias,float(np.max(np.abs(action[:7]-a['q_motor_target']))))
            max_diff=max(max_diff,float(np.max(np.abs(np.asarray(a['q_purpose'])[:7]-a['q_motor_target']))))
            max_state=max(max_state,float(np.max(np.abs(state-s['robot_q_current']))))
            counts['gripper_invalid']+=not s.get('gripper_state_valid',False)
            counts['motor_timeout_frames']+=bool(any(s.get('motor_timeout',[])))
            counts['motor_error_frames']+=bool(any(s.get('motor_error_code',[])))
            counts['feedback_not_fresh']+=not all(s.get('feedback_last_step_fresh',[]))
            segments.add(p.get('record_segment',0));timing.append(p['sample_time_ns'])
            cam_age.extend([(p['sample_time_ns']-v)/1e6 for v in p['camera_frame_times_ns'].values()])
            frames.append((state,action))
            if p['idx'] in [0,150,300]:
                out=ROOT/'reports/runs'/'samples'/path.stem;out.mkdir(parents=True,exist_ok=True)
                for key,record in p['colors'].items():
                    img=Image.open(io.BytesIO(base64.b64decode(record['data']))).convert('RGB')
                    assert img.size==(640,480)
                    img.save(out/f'{p["idx"]:04d}_{key}.jpg')
    assert len(frames)>50 and max_alias<1e-6 and max_state<1e-6
    dt=np.diff(timing)/1e9;assert (dt>0).all()
    state=np.stack([x[0] for x in frames]);action=np.stack([x[1] for x in frames])
    report=dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),frames=len(frames),segments=sorted(segments),goal=meta['text']['goal'],outcome=meta['config'].get('task_outcome'),field_contract=meta['config']['field_contract'],duration_s=(timing[-1]-timing[0])/1e9,dt_s_quantiles=np.quantile(dt,[0,.5,.95,.99,1]).tolist(),gaps_over_0_1s=int((dt>.1).sum()),camera_age_ms_quantiles=np.quantile(cam_age,[0,.5,.95,1]).tolist(),state_range=np.ptp(state,axis=0).tolist(),action_range=np.ptp(action,axis=0).tolist(),max_action_step=np.abs(np.diff(action,axis=0)).max(axis=0).tolist(),action_motor_target_max_diff=max_alias,purpose_motor_target_max_diff=max_diff,quality_counts=dict(counts))
    reports.append(report);print(path.name,len(frames),report['quality_counts'],'segments',segments,'gaps',report['gaps_over_0_1s'],flush=True)
(ROOT/'reports/runs'/'source_audit.json').write_text(json.dumps({'episodes':reports,'total_frames':sum(r['frames'] for r in reports)},indent=2))
print('AUDIT_OK',len(reports),flush=True)
