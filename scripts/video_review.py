"""Complete recorded-video review preparation/player. CPU only; no policy, simulator or promotion writes."""
import argparse
import datetime
import hashlib
import json
import mimetypes
from pathlib import Path
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from loadshift_q.training_gate import read_json,write_json,digest,verify_frozen_evidence


def frame_pages(count,size=48):
    if count<1 or size<1:raise ValueError('Positive frame/page counts required')
    return [(i,min(i+size,count)) for i in range(0,count,size)]


def playback_complete(clip,receipt):
    """Playback is one fact, never a visual judgment. Seeks, decode drops, truncation fail closed."""
    return (receipt.get('clip_id')==clip['id'] and receipt.get('source_sha256')==clip['sha256']
            and receipt.get('event')=='ended' and receipt.get('seeks')==0
            and receipt.get('dropped_frames')==0 and receipt.get('presented_frames',0)>=clip['frames']-1
            and receipt.get('started_at_s',1.)<=.05
            and abs(receipt.get('media_time_s',-1)-clip['duration_s'])<=.08
            and receipt.get('wall_elapsed_s',0)>=clip['duration_s']*.9)


def review_complete(packet,notes,receipts):
    """Coverage/identity proof only. A reviewer still must supply the actual visual verdict and observations."""
    expected={p['id'] for p in packet['pages']}
    viewed=notes.get('viewed_pages',[])
    if len(viewed)!=len(set(viewed)) or set(viewed)!=expected:return False,'Not every chronological page was inspected exactly once'
    if not notes.get('reviewer') or not notes.get('observations'):return False,'No accountable visual observations'
    for clip in packet['clips']:
        if not any(playback_complete(clip,r) for r in receipts):return False,f'Missing complete real playback: {clip["id"]}'
    return True,'Every frame-page and every original clip covered; this is not an automatic pass'


def prepare(evidence,out):
    import cv2
    from PIL import Image,ImageDraw
    evidence=evidence.resolve();out=out.resolve()
    out.relative_to(evidence.parent/'operator-review')
    report=read_json(evidence/'evaluation.json');ok,reason=verify_frozen_evidence(evidence,report)
    if not ok:raise ValueError(reason)
    if (out/'packet.json').exists():raise ValueError('Prepared packet already exists; immutable coverage is never overwritten')
    out.mkdir(parents=True,exist_ok=True);clips=[];pages=[]
    for trial,t in enumerate(report['trials']):
        rows=read_json(evidence/t['timeseries'])
        for kind,key in (('raw','raw_video'),('labeled','video')):
            source=evidence/t[key];cap=cv2.VideoCapture(str(source))
            if not cap.isOpened():raise ValueError(f'Cannot open {source}')
            fps=cap.get(cv2.CAP_PROP_FPS);expected=t['recording']['frames_in_video'];clip_id=f'trial-{trial}-{kind}'
            count=0;page_index=0;sheet=None;draw=None;frame_hashes=[]
            while True:
                good,frame=cap.read()
                if not good:break
                if frame.shape[:2]!=(720,1280):raise ValueError('Native frame dimensions changed')
                if count%48==0:
                    sheet=Image.new('RGB',(1920,960),'#10151e');draw=ImageDraw.Draw(sheet)
                frame_hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
                cell=count%48;x=(cell%8)*240;y=(cell//8)*160
                image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB));image.thumbnail((240,135));sheet.paste(image,(x,y+23))
                draw.text((x+2,y+3),f'{clip_id} f{count} {count/fps:.2f}s',fill='white')
                count+=1
                if count%48==0 or count==expected:
                    path=out/'pages'/f'{clip_id}-{page_index:03d}.jpg';path.parent.mkdir(exist_ok=True);sheet.save(path,quality=94)
                    pages.append(dict(id=f'{clip_id}-{page_index:03d}',clip_id=clip_id,start_frame=count-cell-1,end_frame_exclusive=count,
                                      file=str(path.relative_to(out)),sha256=digest(path),inspected=False))
                    page_index+=1
            cap.release()
            if count!=expected:raise ValueError(f'{clip_id}: decoded{count}, expected{expected}')
            coverage=[(p['start_frame'],p['end_frame_exclusive']) for p in pages if p['clip_id']==clip_id]
            if coverage!=frame_pages(count):raise ValueError('Incomplete or overlapping visual page coverage')
            clips.append(dict(id=clip_id,trial=trial,kind=kind,source=str(source),sha256=digest(source),frames=count,fps=fps,duration_s=count/fps,
                              decoded_frame_sha256=frame_hashes,numeric_success=t['success'],stage=t['scenario']['level']+1))
    packet=dict(schema='complete-video-review-v1',evidence=str(evidence),ready_sha256=digest(evidence/'READY.json'),checkpoint_sha256=report['checkpoint_sha256'],
                evaluation_sha256=report['evaluation_sha256'],clips=clips,pages=pages,total_frames=sum(c['frames'] for c in clips),
                inspection_method='Every native frame in original order; no frame stride. Playback receipts are separate from human/agent visual inspection.',
                promotion_claim=False,created_at=datetime.datetime.now().astimezone().isoformat())
    write_json(out/'packet.json',packet)
    print(json.dumps(dict(packet=str(out/'packet.json'),clips=len(clips),frames=packet['total_frames'],pages=len(pages))),flush=True)


def zoom(packet_path):
    """Derived inspection pages retain every source frame; red robot panels only choose a crop, never a verdict."""
    import cv2
    import numpy as np
    from PIL import Image,ImageDraw
    packet=read_json(packet_path);folder=packet_path.parent;pages=[];centers={}
    for clip in packet['clips']:
        source=Path(clip['source'])
        if digest(source)!=clip['sha256']:raise ValueError('Source video changed')
        cap=cv2.VideoCapture(str(source));count=0;previous=(640,360);boxes=[];missing=[]
        while True:
            good,frame=cap.read()
            if not good:break
            if hashlib.sha256(frame.tobytes()).hexdigest()!=clip['decoded_frame_sha256'][count]:raise ValueError('Decoded source frame changed')
            if clip['kind']=='raw':
                b,g,r=[frame[:,:,i].astype('float32') for i in (0,1,2)]
                ys,xs=np.where((r>90)&(r>g*1.45)&(r>b*1.35))
                found=len(xs)>1
                if found:previous=(int(np.median(xs)),int(np.median(ys)))
                else:missing.append(count)
                centers.setdefault(clip['trial'],[]).append(previous)
            else:previous=centers[clip['trial']][count]
            cx,cy=previous;x0=max(0,min(1280-320,cx-160));y0=max(0,min(720-320,cy-140));boxes.append([x0,y0,320,320])
            if count%48==0:sheet=Image.new('RGB',(1920,1560),'#10151e');draw=ImageDraw.Draw(sheet)
            cell=count%48;x=(cell%8)*240;y=(cell//8)*260
            im=Image.fromarray(cv2.cvtColor(frame[y0:y0+320,x0:x0+320],cv2.COLOR_BGR2RGB));im.thumbnail((240,240));sheet.paste(im,(x,y+20))
            draw.text((x+2,y+2),f'{clip["id"]} f{count} {count/clip["fps"]:.2f}s',fill='white');count+=1
            if count%48==0 or count==clip['frames']:
                name=f'{clip["id"]}-{(count-1)//48:03d}';p=folder/'zoom-pages'/f'{name}.jpg';p.parent.mkdir(exist_ok=True);sheet.save(p,quality=95)
                pages.append(dict(id=name,clip_id=clip['id'],start_frame=count-cell-1,end_frame_exclusive=count,file=str(p.relative_to(folder)),sha256=digest(p)))
        cap.release()
        if count!=clip['frames']:raise ValueError('Incomplete source decode')
        write_json(folder/'zoom-pages'/f'{clip["id"]}-crops.json',dict(boxes=boxes,crop_detection_missing_frames=missing,method='Red robot paint crop heuristic; source-wide pages and video remain authoritative'))
    write_json(folder/'zoom-packet.json',dict(source_packet_sha256=digest(packet_path),pages=pages,frames=packet['total_frames'],promotion_claim=False))
    print(json.dumps(dict(zoom_pages=len(pages),frames=packet['total_frames'])),flush=True)


HTML='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>LoadShift 심사 영상 전체 재생</title>
<style>body{margin:24px;background:#10151e;color:#e9edf3;font:16px system-ui}main{max-width:1400px;margin:auto}video{width:100%;height:55vh;object-fit:contain;background:black}button,select{font:inherit;padding:10px;margin:4px}#status{white-space:pre-wrap;background:#202938;padding:14px}h1{font-size:24px}.warn{color:#ffd55b}</style>
<main><h1>완료된 심사 영상 · 원본 그대로 전체 재생</h1><p id="source"></p><p class="warn">재생 완료는 통과 판정이 아닙니다. 영상 내용·전체 시계열·정확한 정책 SHA를 함께 확인합니다.</p>
<select id="select"></select><button id="play">선택 영상 처음부터 재생</button><button id="all">8개 영상 순서대로 전체 재생</button>
<button id="retry">누락 있는 영상만 0.5배 재생</button><video id="video" muted playsinline preload="auto"></video><div id="status">준비 중</div><details><summary>프레임 확인 페이지</summary><div id="pages"></div></details></main>
<script>
let packet,selected,started=0,startMedia=0,seeks=0,presented=0,auto=false,busy=false,receipts=[],lastFrame=0,queue=[],rate=1;
const video=document.getElementById('video'),select=document.getElementById('select'),status=document.getElementById('status');
function report(){status.textContent=JSON.stringify({clip:selected?.id,playing:!video.paused,time:video.currentTime,duration:video.duration,presented,seeks,receipts:receipts.map(x=>({clip:x.clip_id,valid:x.playback_valid}))},null,2)}
function track(now,meta){presented++;lastFrame=meta.mediaTime;report();video.requestVideoFrameCallback(track)}
async function start(index){if(busy)return;busy=true;selected=packet.clips[index];select.value=String(index);video.pause();video.src='/media/'+selected.id;video.load();
 await new Promise((resolve,reject)=>{video.oncanplaythrough=resolve;video.onerror=()=>reject(new Error('Video load failed'))});
 seeks=0;presented=0;lastFrame=0;startMedia=video.currentTime;video.playbackRate=rate;started=performance.now();await video.play();busy=false;report()}
video.addEventListener('seeking',()=>{seeks++;report()});
video.addEventListener('ended',async()=>{let quality=video.getVideoPlaybackQuality();let r={clip_id:selected.id,source_sha256:selected.sha256,event:'ended',seeks,presented_frames:presented,dropped_frames:quality.droppedVideoFrames,started_at_s:startMedia,media_time_s:video.currentTime,wall_elapsed_s:(performance.now()-started)/1000,last_frame_time_s:lastFrame};
 let response=await fetch('/receipt',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(r)});r=await response.json();receipts.push(r);report();
 if(queue.length)await start(queue.shift());else auto=false});
document.getElementById('play').onclick=()=>{auto=false;queue=[];rate=1;start(Number(select.value))};document.getElementById('all').onclick=()=>{auto=true;rate=1;queue=packet.clips.map((_,i)=>i);start(queue.shift())};
document.getElementById('retry').onclick=()=>{rate=.5;queue=packet.clips.map((c,i)=>receipts.some(r=>r.clip_id===c.id&&r.playback_valid)?null:i).filter(i=>i!==null);if(queue.length)start(queue.shift())};
Promise.all([fetch('/packet').then(r=>r.json()),fetch('/history').then(r=>r.json())]).then(([p,h])=>{packet=p;receipts=h;document.getElementById('source').textContent=`Stage ${p.stage} · ${p.completed_updates} PPO · ${p.ready_sha256}`;p.clips.forEach((c,i)=>{let o=document.createElement('option');o.value=i;o.textContent=`${c.id} / Stage ${c.stage} / ${c.duration_s.toFixed(2)}초`;select.append(o)});p.pages.forEach(p=>{let a=document.createElement('a');a.href='/page/'+p.id;a.textContent=p.id+' ';a.style.color='#97caff';document.getElementById('pages').append(a)});video.requestVideoFrameCallback(track);report()});
</script></html>'''


def serve(packet_path,port):
    packet_path=packet_path.resolve();folder=packet_path.parent;packet=read_json(packet_path);report=read_json(Path(packet['evidence'])/'evaluation.json')
    packet.update(stage=report['level']+1,completed_updates=report['completed_updates'])
    clips={c['id']:c for c in packet['clips']};pages={p['id']:p for p in packet['pages']};lock=threading.Lock()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*_):pass
        def data(self,body,kind):
            self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        def do_GET(self):
            path=urlparse(self.path).path
            if path=='/':return self.data(HTML.encode(), 'text/html; charset=utf-8')
            if path=='/packet':return self.data(json.dumps(packet).encode(),'application/json')
            if path=='/history':
                history=folder/'playback.jsonl'
                with lock:rows=[json.loads(s) for s in history.read_text(encoding='utf-8').splitlines()] if history.exists() else []
                return self.data(json.dumps(rows).encode(),'application/json')
            if path.startswith('/page/') and path[6:] in pages:
                return self.data((folder/pages[path[6:]]['file']).read_bytes(),'image/jpeg')
            if path.startswith('/media/') and path[7:] in clips:
                source=Path(clips[path[7:]]['source']);size=source.stat().st_size;header=self.headers.get('Range')
                match=re.fullmatch(r'bytes=(\d+)-(\d*)',header or '')
                start=int(match[1]) if match else 0;end=min(int(match[2]) if match and match[2] else size-1,size-1)
                if start> end or start>=size:return self.send_error(416)
                self.send_response(206 if match else 200);self.send_header('Content-Type','video/mp4');self.send_header('Accept-Ranges','bytes');self.send_header('Content-Length',str(end-start+1))
                if match:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
                self.end_headers()
                try:
                    with source.open('rb') as f:
                        f.seek(start);remaining=end-start+1
                        while remaining:
                            part=f.read(min(262144,remaining));self.wfile.write(part);remaining-=len(part)
                except (BrokenPipeError,ConnectionResetError):pass
                return
            self.send_error(404)
        def do_POST(self):
            if self.path!='/receipt':return self.send_error(404)
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=8192:return self.send_error(400)
            receipt=json.loads(self.rfile.read(size));clip=clips.get(receipt.get('clip_id'))
            if not clip:return self.send_error(400)
            receipt.update(playback_valid=playback_complete(clip,receipt),received_at=datetime.datetime.now().astimezone().isoformat(),visual_judgment=False)
            with lock:
                with (folder/'playback.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(receipt)+'\n')
            self.data(json.dumps(receipt).encode(),'application/json')
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(json.dumps(dict(url=f'http://127.0.0.1:{port}',pid=__import__('os').getpid(),packet=str(packet_path))),flush=True)
    server.serve_forever()


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='mode',required=True)
    prep=sub.add_parser('prepare');prep.add_argument('--evidence',type=Path,required=True);prep.add_argument('--out',type=Path,required=True)
    web=sub.add_parser('serve');web.add_argument('--packet',type=Path,required=True);web.add_argument('--port',type=int,default=4317)
    close=sub.add_parser('zoom');close.add_argument('--packet',type=Path,required=True)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.evidence,a.out)
    elif a.mode=='zoom':zoom(a.packet)
    else:serve(a.packet,a.port)


if __name__=='__main__':main()
