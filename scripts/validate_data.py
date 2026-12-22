import json,base64,io
from pathlib import Path
import numpy as np,pyarrow.parquet as pq
from PIL import Image
from mcap.reader import make_reader
from lerobot.datasets.lerobot_dataset import LeRobotDataset
R=Path(__file__).resolve().parents[1];audit=json.loads((R/'reports/runs/source_audit.json').read_text())
d=LeRobotDataset('local/r1_eyebrow_second_tier',root=R/'data',video_backend='torchcodec')
assert len(d)==audit['total_frames'] and d.num_episodes==30 and d.fps==30
rows=[];global_idx=0
for e in audit['episodes']:
    states=[];actions=[];checks={0,e['frames']//2,e['frames']-1};image_errors=[]
    with open(e['source'],'rb') as f:
        for _,c,m in make_reader(f).iter_messages(topics=['/whole_body/frame']):
            x=json.loads(m.data);states.append(x['states']['joint_state']);actions.append(x['actions']['action'])
            if x['idx'] in checks:
                y=d[global_idx+x['idx']]
                assert np.allclose(y['observation.state'],states[-1],atol=1e-6,rtol=0)
                assert np.allclose(y['action'],actions[-1],atol=1e-6,rtol=0)
                for camera,key in [('color_0_head_left','observation.images.head_left'),('color_3_wrist_right','observation.images.wrist_right')]:
                    raw=np.asarray(Image.open(io.BytesIO(base64.b64decode(x['colors'][camera]['data']))).convert('RGB')).astype(float)
                    decoded=y[key].numpy().transpose(1,2,0)*255
                    mse=np.mean((raw-decoded)**2);psnr=10*np.log10(255**2/max(mse,1e-12));image_errors.append(psnr)
                    assert psnr>25,(e['source'],x['idx'],key,psnr)
    # Compare every stored scalar, not just the three image samples.
    converted=d.hf_dataset.select(range(global_idx,global_idx+len(states)))
    assert np.allclose(np.array(converted['observation.state']),states,atol=1e-6,rtol=0)
    assert np.allclose(np.array(converted['action']),actions,atol=1e-6,rtol=0)
    rows.append({'source':e['source'],'frames':len(states),'min_image_psnr_db':min(image_errors)})
    global_idx+=len(states);print('PARITY_OK',Path(e['source']).name,flush=True)
report={'episodes':rows,'frames':len(d),'fps':d.fps,'scalar_parity_atol':1e-6,'image_check':'first/middle/last per episode, both cameras','minimum_image_psnr_db':min(r['min_image_psnr_db'] for r in rows),'train_episodes':list(range(27)),'validation_episodes':[27,28,29]}
(R/'reports/runs/dataset_validation.json').write_text(json.dumps(report,indent=2));print('DATASET_VALIDATION_OK',flush=True)
