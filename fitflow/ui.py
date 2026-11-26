"""Native-speed video and timestamped webcam input; Exercise and Coaching only."""
import html
import json
import math
import time
import threading
from pathlib import Path
import cv2
import numpy as np
import gradio as gr
from .engine import LiveEngine, LatestSlot

def create_app(runtime,log_dir):
    log_dir=Path(log_dir)
    MAX_RESULT_AGE_S=runtime.max_result_age_s
    recognize,score,speech_line=runtime.recognize,runtime.score,runtime.speech_line
    mean=runtime.mean
    gpu_worker_context=runtime.worker_context
    def live_feedback_line(item):
        started = time.monotonic()
        with engine.lock:
            engine.counts['feedback_attempts'] += 1
        line = speech_line(item)
        ended = time.monotonic()
        with engine.lock:
            latest = engine.decision
            age = ended-item['created']
            empty = not bool(str(line or '').strip())
            route_mismatch = latest is None or (latest['exercise'],latest['status']) != (item['exercise'],item['status'])
            phase_mismatch = (not route_mismatch and item['status']=='deviated' and latest['phase']!=item['phase'])
            if empty:
                engine.counts['feedback_empty'] += 1
            if age > MAX_RESULT_AGE_S:
                engine.counts['feedback_age_rejections'] += 1
            if route_mismatch:
                engine.counts['feedback_route_rejections'] += 1
            if phase_mismatch:
                engine.counts['feedback_phase_rejections'] += 1
            engine.live_feedback_last = dict(generation_s=round(ended-started,3),
                input_age_s=round(age,3),empty=empty,route_changed=route_mismatch,
                phase_changed=phase_mismatch,age_limit_s=MAX_RESULT_AGE_S)
        return line

    class LatestVideoBatchSource:
        """Decode six real frames ending at the latest browser playback time."""
        def __init__(self,path,who,left,stop):
            self.path,self.who,self.left,self.stop=str(path),who,float(left),float(stop)
            self.sid,self.cancel=engine.start('video',who)
            self.box=LatestSlot()
            self.last_seq=-1
            self.thread=__import__('threading').Thread(target=self.run,daemon=True)
            self.thread.start()

        def submit(self,position):
            self.box.put((float(position),time.monotonic()))

        def close(self,discard=True):
            if discard:
                self.cancel.set()
                self.box.clear()
            if discard:
                self.box.close()
            else:
                with self.box.condition:
                    self.box.closed=True
                    self.box.condition.notify_all()

        def next_request(self):
            with self.box.condition:
                self.box.condition.wait_for(lambda:self.cancel.is_set() or self.box.closed or self.box.value is not None,timeout=.25)
                if self.cancel.is_set():
                    return None
                value,self.box.value=self.box.value,None
                return value

        def run(self):
            cap=cv2.VideoCapture(self.path)
            try:
                fps=float(cap.get(cv2.CAP_PROP_FPS))
                if not cap.isOpened() or not math.isfinite(fps) or fps<=0:
                    raise ValueError('Cannot decode source video.')
                while not self.cancel.is_set():
                    request=self.next_request()
                    if request is None:
                        if self.box.closed or self.cancel.is_set():
                            break
                        continue
                    position,received=request
                    position=min(position,self.stop-1/fps)
                    seq=int(math.floor((position-self.left)*5+1e-6))
                    if seq<5 or (self.last_seq>=0 and seq-self.last_seq<2):
                        continue
                    end=self.left+seq/5
                    stamps=[end-1+i/5 for i in range(6)]
                    targets=[max(0,int(math.floor(t*fps+1e-6))) for t in stamps]
                    frames=[]
                    for target in targets:
                        if self.cancel.is_set():
                            break
                        current=int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                        if current>target or target-current>fps:
                            cap.set(cv2.CAP_PROP_POS_FRAMES,target)
                            current=target
                        while current<target:
                            if not cap.grab():
                                raise ValueError('Video frame could not be decoded.')
                            current+=1
                        ok,bgr=cap.read()
                        if not ok:
                            raise ValueError('Video frame could not be decoded.')
                        frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
                    with engine.lock:
                        if self.cancel.is_set() or not engine.active or engine.source_id!=self.sid:
                            break
                        if len(frames)!=6:
                            continue
                        engine.preview=frames[-1]
                        engine.source_s=end
                        engine.windows.put(dict(source_id=self.sid,seq=seq,source_s=end,
                            created=received-(position-end),frames=tuple(frames)))
                        engine.counts['frames_received']+=6
                        engine.counts['windows_published']+=1
                        engine.counts['video_complete_batches']+=1
                        engine.live_video_stamps=stamps
                        self.last_seq=seq
            except Exception as exc:
                with engine.lock:
                    if engine.source_id==self.sid:
                        engine.error=f'Video batch source: {exc}'
            finally:
                cap.release()

    def close_native_video(who):
        context=_native_media.get(who)
        if context and context.get('worker'):
            context['worker'].close()
            context['worker']=None

    def sync_video_clock(packet,request):
        if not isinstance(packet,dict):
            return
        who=owner(request)
        context=_native_media.get(who)
        if not context or packet.get('token')!=context['token'] or not packet.get('matched'):
            return
        position=packet.get('position')
        if not isinstance(position,(int,float)) or not math.isfinite(position):
            return
        position=max(context['left'],float(position))
        if packet.get('ended') or position>=context['stop']-.03:
            worker=context.get('worker')
            if worker and not worker.box.closed:
                worker.submit(context['stop'])
                worker.close(discard=False)
            with engine.lock:
                if engine.owner==who and engine.mode=='video':
                    engine.eof=True
            context['playing']=False
            return
        playing=not packet.get('paused',True) and not packet.get('seeking',False) and packet.get('ready',False)
        if not playing:
            if context['playing']:
                close_native_video(who)
                engine.stop(who)
            context['playing']=False
            return
        seek_id=packet.get('seek_id',0)
        with engine.lock:
            active=engine.active and engine.owner==who and engine.mode=='video'
        restart=(not context['playing'] or not active or seek_id!=context.get('seek_id'))
        if restart:
            close_native_video(who)
            context['worker']=LatestVideoBatchSource(context['path'],who,context['left'],context['stop'])
        context['worker'].submit(position)
        context.update(playing=True,seek_id=seek_id)

    def live_recognize_batch(frames):
        if len(frames)!=6:
            raise ValueError(f'Expected six RGB frames, received {len(frames)}')
        # recognize() performs one generate(), captures one prefill hidden state,
        # and returns that very vector. No independent feature-extraction call.
        exercise,phase,feature=recognize(frames)
        if feature.ndim!=1 or feature.numel()!=mean.numel():
            raise ValueError('Prefill feature dimension does not match the DAE scaler.')
        with engine.lock:
            engine.counts['six_frame_vlm_batches']+=1
            engine.counts['prefill_features_reused']+=1
        return exercise,phase,feature

    def owner(request):
        return request.session_hash or 'local'

    def card(label, value, detail=''):
        return (f'<div class="metric"><div class="eyebrow">{html.escape(label)}</div>'
                f'<div class="value">{html.escape(str(value))}</div>'
                f'<div class="muted">{html.escape(detail)}</div></div>')

    def poll(request: gr.Request):
        state = engine.snapshot(owner(request))
        d, reply = state.get('decision'), state.get('reply')
        exercise = ((d.get('exercise') or '').replace('_',' ').title() if d else '') or '...'
        cards = '<div class="metrics">'+card('EXERCISE',exercise)+'</div>'
        line = str(reply.get('text') or '').strip() if reply else ''
        line = line or '...'
        feedback_html = (
            '<div class="coach">'
            '<div class="eyebrow">COACHING</div>'
            f'<div class="coachline">{html.escape(line)}</div></div>'
        )
        counts = state.get('counts',{})
        busy = ', '.join(k for k,v in state.get('busy',{}).items() if v) or '...'
        diagnostics = (f"Error: {state.get('error') or 'none'}\nWorkers: {busy}\nReceived frames: {counts.get('frames_received',0)} | "
                       f"Published windows: {counts.get('windows_published',0)}\n"
                       f"VLM calls: {counts.get('vlm_calls',0)} | DAE calls: {counts.get('dae_calls',0)}\n"
                       f"Overwritten pending items: {state.get('drops',{})}\n"
                       f"Fresh normal messages: {counts.get('normal_messages',0)} | "
                       f"Fresh deviation messages: {counts.get('deviated_messages',0)}\n"
                       'One prefill capture per recognition; no second hidden-state forward.')
        with engine.lock:
            diagnostics += '\nFeedback counters: '+str({k:v for k,v in engine.counts.items() if k.startswith('feedback_') or k=='invalid_or_stale_messages'})
            diagnostics += '\nLast feedback attempt: '+str(getattr(engine,'live_feedback_last',None))
            diagnostics += '\nWebcam window span: '+str(getattr(engine,'live_webcam_span_s',None))
            diagnostics += '\nCamera window rejections: '+str(engine.counts.get('webcam_window_span_rejections',0))
            diagnostics += '\n6-frame VLM batches / prefill features reused: '+str((engine.counts.get('six_frame_vlm_batches',0),engine.counts.get('prefill_features_reused',0)))
        return cards, feedback_html, diagnostics

    def export_trace(request: gr.Request):
        with engine.lock:
            if engine.owner not in (None, owner(request)):
                raise gr.Error('This is not your session.')
            records = list(engine.events)
        destination = log_dir/time.strftime('%Y%m%d_%H%M%S')
        destination.mkdir(parents=True,exist_ok=True)
        path = destination/'live_trace.jsonl'
        with path.open('w',encoding='utf-8') as handle:
            for record in records:
                handle.write(json.dumps(record,ensure_ascii=False)+'\n')
        return str(path)

    def prepare_native_video(path, request, left=0., stop=None):
        import uuid
        path = str(path)
        cap = cv2.VideoCapture(path)
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or count <= 1:
                raise ValueError('Cannot decode this video.')
        finally:
            cap.release()
        stop = count/fps if stop is None else min(float(stop), count/fps)
        if stop-float(left) < 1.05:
            raise ValueError('At least 1.05 seconds of video are needed.')
        who = owner(request)
        close_native_video(who)
        engine.stop(who)
        _webcam_context.pop(who,None)
        meta = dict(token=uuid.uuid4().hex,left=float(left),stop=stop,stem=Path(path).stem)
        _native_media[who] = dict(meta,path=path,playing=False,seek_id=None)
        return ('Video ready · native 1× playback',
                gr.update(value=path,visible=True,playback_position=float(left)),
                gr.update(visible=False,value=None),meta)

    def begin_upload(file, request: gr.Request):
        try:
            if not file:
                raise ValueError('Upload a video first.')
            return prepare_native_video(file,request)
        except Exception as exc:
            return str(exc),gr.update(),gr.update(),gr.update()

    def begin_camera(request: gr.Request):
        try:
            import uuid
            who=owner(request)
            close_native_video(who)
            sid,_=engine.start('webcam',who)
            _native_media.pop(who,None)
            token=uuid.uuid4().hex
            _webcam_context[who]=dict(token=token,sid=sid,last_seq=-1,offset=None)
            return ('Camera armed. Start the camera and allow permission.',
                    gr.update(value=None,visible=False),gr.update(visible=True),
                    dict(kind='webcam',token=token))
        except Exception as exc:
            return str(exc),gr.update(),gr.update(),gr.update()

    def stop_source(request: gr.Request):
        try:
            close_native_video(owner(request))
            engine.stop(owner(request))
            _native_media.pop(owner(request),None)
            _webcam_context.pop(owner(request),None)
            return 'Stopped.',gr.update(),gr.update(visible=False,value=None),None
        except Exception as exc:
            return str(exc),gr.update(),gr.update(),gr.update()

    def camera_frame(rgb,request: gr.Request):
        # Only a transport heartbeat; the browser's timestamped 5-Hz capture below
        # supplies inference frames. Never mix server-arrival timestamps with them.
        if rgb is not None:
            with engine.lock:
                if engine.owner==owner(request) and engine.mode=='webcam':
                    engine.counts['webcam_transport_heartbeats']+=1

    def sync_webcam_frames(packet,request):
        import base64,io
        from PIL import Image
        who=owner(request)
        with _webcam_packet_lock:
            context=_webcam_context.get(who)
            if not context or packet.get('token')!=context['token']:
                return
            with engine.lock:
                if not engine.active or engine.owner!=who or engine.mode!='webcam' or engine.source_id!=context['sid']:
                    return
                engine.counts['webcam_client_polls']+=1
            rows=packet.get('frames') or []
            if not rows:
                return
            if len(rows)>6:
                raise ValueError('Webcam packet exceeds the six-frame ring.')
            rows=sorted(rows,key=lambda row:int(row['seq']))
            seqs=[int(row['seq']) for row in rows]
            times=[float(row['t']) for row in rows]
            if len(set(seqs))!=len(seqs) or not np.isfinite(times).all():
                raise ValueError('Invalid webcam timestamps or sequence IDs.')
            if context['offset'] is None:
                context['offset']=time.monotonic()-times[-1]
            received_seq=context.get('received_seq',-1)
            new_count=sum(seq>received_seq for seq in seqs)
            context['received_seq']=max(received_seq,seqs[-1])
            with engine.lock:
                engine.counts['frames_received']+=new_count
                engine.source_s=float(rows[-1]['elapsed'])
            if not new_count:
                return
            if len(rows)<6:
                raw=base64.b64decode(rows[-1]['jpeg'].split(',',1)[1])
                with engine.lock:
                    engine.preview=np.asarray(Image.open(io.BytesIO(raw)).convert('RGB'))
                return
            if context['last_seq']>=0 and seqs[-1]-context['last_seq']<2:
                return
            span=times[-1]-times[0]
            # Never pretend a frozen/background camera supplied a one-second window.
            if any(b<=a for a,b in zip(times,times[1:])) or not .7<=span<=1.8:
                with engine.lock:
                    engine.counts['webcam_window_span_rejections']+=1
                return
            frames=[]
            for row in rows:
                raw=base64.b64decode(row['jpeg'].split(',',1)[1])
                frames.append(np.asarray(Image.open(io.BytesIO(raw)).convert('RGB')))
            with engine.lock:
                if not engine.active or engine.source_id!=context['sid']:
                    return
                engine.preview=frames[-1]
                engine.windows.put(dict(source_id=context['sid'],seq=seqs[-1],
                    source_s=float(rows[-1]['elapsed']),created=times[-1]+context['offset'],
                    frames=tuple(frames)))
                engine.counts['windows_published']+=1
                engine.counts['webcam_complete_batches']+=1
                engine.live_webcam_span_s=round(span,3)
            context['last_seq']=seqs[-1]

    def native_poll(packet,request: gr.Request):
        try:
            if isinstance(packet,dict) and packet.get('kind')=='webcam':
                sync_webcam_frames(packet,request)
            else:
                sync_video_clock(packet,request)
        except Exception as exc:
            with engine.lock:
                if engine.owner in (None,owner(request)):
                    engine.error = f'Video synchronization: {exc}'
        return poll(request)

    engine=LiveEngine(live_recognize_batch,score,live_feedback_line,gpu_worker_context)
    _native_media={}
    _webcam_context={}
    _webcam_packet_lock=threading.Lock()

    NATIVE_CLOCK_JS = r'''(meta) => {
      const video=document.querySelector('#native-player video');
      const clearCamera=()=>{
        if(window._motionCameraCapture){clearInterval(window._motionCameraCapture.timer);window._motionCameraCapture=null;}
      };
      if(!meta || !meta.token){clearCamera();if(video && !video.paused)video.pause();return [{}];}
      if(meta.kind==='webcam'){
        if(video && !video.paused)video.pause();
        if(!window._motionCameraCapture || window._motionCameraCapture.token!==meta.token){
          clearCamera();
          const state={token:meta.token,rows:[],seq:0,origin:null,timer:null};
          const canvas=document.createElement('canvas');
          state.timer=setInterval(()=>{
            const camera=document.querySelector('#native-camera video');
            if(!camera || camera.readyState<2 || !camera.videoWidth)return;
            const now=performance.now()/1000;
            if(state.origin===null)state.origin=now;
            canvas.width=camera.videoWidth;canvas.height=camera.videoHeight;
            canvas.getContext('2d').drawImage(camera,0,0);
            state.rows.push({seq:state.seq++,t:now,elapsed:now-state.origin,jpeg:canvas.toDataURL('image/jpeg',.9)});
            if(state.rows.length>6)state.rows.shift();
          },200);
          window._motionCameraCapture=state;
        }
        return [{kind:'webcam',token:meta.token,frames:window._motionCameraCapture.rows.slice()}];
      }
      clearCamera();
      if(!video)return [{token:meta.token,matched:false}];
      let source='';try{source=decodeURIComponent(video.currentSrc || video.src || '');}catch(e){}
      const matched=source.includes(meta.stem);
      if(!matched || video.readyState<2)return [{token:meta.token,matched:false}];
      if(video._motionToken!==meta.token){
        video._motionToken=meta.token;
        video._motionSeek=0;
        if(!video._motionSeekHook){
          video.addEventListener('seeking',()=>{video._motionSeek=(video._motionSeek||0)+1;});
          video._motionSeekHook=true;
        }
        video.currentTime=meta.left;
        video.playbackRate=1;
        video.play().catch(()=>{});
      }
      if(video.playbackRate!==1)video.playbackRate=1;
      if(video.currentTime>=meta.stop && !video.paused)video.pause();
      return [{token:meta.token,matched:true,position:video.currentTime,
               paused:video.paused,seeking:video.seeking,ready:video.readyState>=3,
               ended:video.ended || video.currentTime>=meta.stop,
               seek_id:video._motionSeek||0}];
    }'''
    CSS = '''
    .gradio-container {max-width:1380px!important; font-family:Inter,system-ui,sans-serif!important;}
    .hero {background:linear-gradient(120deg,#142033,#244e5d);padding:28px 32px;border-radius:22px;color:#f4f8ff;margin-bottom:18px;}
    .hero h1 {font-size:32px;margin:4px 0 10px;font-weight:700;letter-spacing:-.8px;color:#fff;}
    .hero p {color:#c2d7e5;margin:0;font-size:15px;}
    .eyebrow {font-size:11px;font-weight:700;letter-spacing:1.8px;color:#72929f;margin-bottom:10px;}
    .metrics {display:grid;grid-template-columns:1fr;gap:10px;}
    .metric {background:#f0f5f8;border:1px solid #dae5eb;border-radius:16px;padding:17px 20px;}
    .value {font-size:24px;font-weight:650;color:#173348;line-height:1.3;margin-bottom:5px;}
    .muted {font-size:12px;color:#718291;line-height:1.6;}
    .streamline {display:flex;justify-content:space-between;font-size:12px;font-weight:650;padding:17px 2px 5px;}
    .coach {background:#f0f5f8;border-radius:15px;padding:22px;margin:10px 0;border-left:4px solid #65b9a8;}
    .coachline {font-size:23px;font-weight:600;line-height:1.5;color:#173348;margin-bottom:14px;}
    .error {background:#fff0ee;color:#ad3b39;border-radius:8px;padding:10px;margin-top:10px;}
    #monitor {border-radius:18px;overflow:hidden;}
    footer {display:none!important;}
    '''
    with gr.Blocks(title='Fit&Flow · Live RGB') as app:
        gr.HTML('<div class="hero"><div class="eyebrow" style="color:#84d9cb">REAL-TIME EXERCISE INTELLIGENCE</div>'
                '<h1>Fit&Flow</h1></div>')
        monitor = gr.Video(label='Live input',interactive=False,autoplay=True,
                           height=460,elem_id='native-player',buttons=[])
        camera = gr.Image(sources=['webcam'],streaming=True,type='numpy',
                          label='Live camera',height=460,visible=False,elem_id='native-camera',
                          webcam_options=gr.WebcamOptions(mirror=False))
        media_meta = gr.JSON(value=None,visible=False)
        assessment = gr.HTML('<div class="metrics">'+card('EXERCISE','...')+'</div>')
        coaching = gr.HTML('<div class="coach"><div class="eyebrow">COACHING</div>'
                          '<div class="coachline">...</div></div>')
        with gr.Tabs():
            with gr.Tab('Upload a video'):
                gr.Markdown('영상은 원래 FPS·1배속으로 재생됩니다. 모델은 별도로 최신 윈도우를 실시간 추론합니다.')
                with gr.Row():
                    upload = gr.File(label='Upload MP4 / MOV / AVI',file_types=['video'],type='filepath')
                    with gr.Column():
                        upload_start = gr.Button('▶ Start uploaded video',variant='primary')
            with gr.Tab('Webcam'):
                gr.Markdown('① Arm webcam → ② 카메라 시작·권한 허용. 카메라는 계속 입력하고 추론은 최신 윈도우를 사용합니다. '
                            'Colab에서는 아래 생성되는 HTTPS 링크를 새 탭으로 여세요.')
                camera_start = gr.Button('◎ Arm webcam',variant='primary')

        with gr.Row():
            stop_button = gr.Button('■ Stop input',variant='stop')
            command_status = gr.Textbox(label='Session',interactive=False,value='Ready. Choose a source to start.')
        with gr.Accordion('Live pipeline diagnostics',open=False):
            diagnostic = gr.Textbox(label='Asynchronous workers',lines=7,interactive=False)
            export_button = gr.Button('Save this live trace')
            trace_file = gr.File(label='Session trace',interactive=False)
        upload_start.click(begin_upload,[upload],[command_status,monitor,camera,media_meta],queue=False)
        camera_start.click(begin_camera,None,[command_status,monitor,camera,media_meta],queue=False)
        camera.stream(camera_frame,[camera],None,stream_every=1.0,queue=False,
                      concurrency_limit=1,show_progress='hidden')
        stop_button.click(stop_source,None,[command_status,monitor,camera,media_meta],queue=False)
        export_button.click(export_trace,None,[trace_file],queue=False)
        timer = gr.Timer(0.25)
        timer.tick(native_poll,[media_meta],[assessment,coaching,diagnostic],queue=False,
                   show_progress='hidden',js=NATIVE_CLOCK_JS,concurrency_limit=1)

    def close():
        for context in _native_media.values():
            if context.get('worker'):context['worker'].close()
        engine.close()
    app.fitflow_close=close
    app.fitflow_css=CSS
    return app,engine

