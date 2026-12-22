"""Offline RGB-only visualization; generated depths are never policy inputs."""
import argparse,base64,io,json,time,subprocess,sys
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
from mcap.reader import make_reader
from lerobot.policies.lingbot_vla_v2.model_core.depth_teachers import MoGe2,load_depth_teacher
from mdm.model.v2 import MDMModel
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--models',type=Path,default=ROOT/'models');p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--stride',type=int,default=15);p.add_argument('--max-frames',type=int,default=40);a=p.parse_args()
assert a.stride>0 and a.max_frames>0
assert not a.output.exists(),f'Output already exists: {a.output}'
a.output.mkdir(parents=True)
moge=load_depth_teacher(MoGe2,str(a.models/'moge-2-vitb-normal/model.pt')).cuda().eval().requires_grad_(False)
depth_model=MDMModel.from_pretrained(str(a.models/'lingbot-depth-v0.5/model.pt')).cuda().eval().requires_grad_(False)
rgb_frames=[];depths=[];refined=[];records=[]
with a.source.open('rb') as f,torch.inference_mode():
 for _,c,m in make_reader(f).iter_messages(topics=['/whole_body/frame']):
  x=json.loads(m.data)
  if x['idx']%a.stride:continue
  views=[];initial=[];processed=[];durations=[]
  for camera in ['color_0_head_left','color_3_wrist_right']:
   rgb=np.asarray(Image.open(io.BytesIO(base64.b64decode(x['colors'][camera]['data']))).convert('RGB'))
   image=torch.from_numpy(rgb.copy()).permute(2,0,1).float().cuda()[None]/255
   torch.cuda.synchronize();t=time.perf_counter()
   d=moge.depth(image,num_tokens=1200)
   assert torch.isfinite(d).all() and (d>0).any()
   # Estimated depth is an input prior, not a sensor measurement.
   d=d.clamp_min(.001)
   result=depth_model.infer(image,depth_in=d,num_tokens=1200,apply_mask=False)['depth']
   torch.cuda.synchronize();elapsed=time.perf_counter()-t
   assert result.shape==d.shape and torch.isfinite(result).all() and (result>0).any()
   views.append(rgb);initial.append(d[0].cpu().numpy());processed.append(result[0].cpu().numpy());durations.append(elapsed)
  rgb_frames.append(views);depths.append(initial);refined.append(processed)
  records.append({'source_frame':x['idx'],'sample_time_ns':x['sample_time_ns'],'inference_s_per_camera':durations})
  print('DEPTH_FRAME',x['idx'],durations,flush=True)
  if len(records)>=a.max_frames:break
assert len(records)>=2
np.savez_compressed(a.output/'depths.npz',moge=np.stack(depths),lingbot=np.stack(refined),source_frame=np.array([r['source_frame'] for r in records]),sample_time_ns=np.array([r['sample_time_ns'] for r in records]))
# Fixed ranges over the whole clip avoid per-frame contrast changes; each method has its own scale.
ranges=[[np.percentile(np.stack(ds)[:,camera],[2,98]) for ds in [depths,refined]] for camera in range(2)]
import shutil
ffmpeg=shutil.which('ffmpeg')
if ffmpeg is None:raise FileNotFoundError('Install ffmpeg and add it to PATH')
cmd=[str(ffmpeg),'-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1440x800','-framerate',str(30/a.stride),'-i','-','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(a.output/'rgb_depth_comparison.mp4')]
proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stderr=(a.output/'ffmpeg.log').open('w'))
for i,views in enumerate(rgb_frames):
 canvas=np.zeros((800,1440,3),np.uint8)
 for camera,rgb in enumerate(views):
  panels=[cv2.resize(rgb,(480,360))]
  for d,(lo,hi) in zip([depths[i][camera],refined[i][camera]],ranges[camera],strict=True):
   gray=np.uint8(255*np.clip((d-lo)/max(hi-lo,1e-6),0,1));color=cv2.cvtColor(cv2.applyColorMap(gray,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB);panels.append(cv2.resize(color,(480,360)))
  offset=camera*400;canvas[offset+40:offset+400]=np.concatenate(panels,axis=1)
  name=['Head','Right wrist'][camera]
  for j,title in enumerate([f'RGB | {name}','MoGe-2 | Estimated depth','LingBot-Depth | Estimated prior']):cv2.putText(canvas,title,(j*480+8,offset+25),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
 proc.stdin.write(canvas.tobytes())
 if i==len(rgb_frames)//2:Image.fromarray(canvas).save(a.output/'preview.jpg')
proc.stdin.close();assert proc.wait()==0
from torchcodec.decoders import VideoDecoder
decoder=VideoDecoder(str(a.output/'rgb_depth_comparison.mp4'));assert len(decoder)==len(records)
report={'source':str(a.source),'frames':records,'source_fps':30,'output_fps':30/a.stride,'depth_units':'model estimates, not calibrated sensor depth','color_ranges_p2_p98':[[v.tolist() for v in camera] for camera in ranges],'policy_receives_depth':False,'cameras':['head_left','wrist_right'],'frozen_weights':True,'models':['microsoft/moge-2-vitb-normal (LeRobot teacher implementation)','robbyant/lingbot-depth-pretrain-vitl-14-v0.5'],'decoded_frames':len(decoder)}
(a.output/'report.json').write_text(json.dumps(report,indent=2));print('DEPTH_VIDEO_OK',flush=True)
