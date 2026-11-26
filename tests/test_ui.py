import base64,io,time,unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from PIL import Image
import fitflow.ui as ui

class Feature:
    ndim=1
    def numel(self):return 2

class Capture:
    def __init__(self,*args):self.pos=0
    def get(self,key):return {1:30,2:600,3:self.pos}[key]
    def isOpened(self):return True
    def release(self):pass
    def set(self,key,value):self.pos=int(value);return True
    def grab(self):self.pos+=1;return True
    def read(self):
        value=self.pos;self.pos+=1
        return True,np.full((8,8,3),value%255,dtype=np.uint8)

def wait_for(predicate):
    end=time.monotonic()+3
    while time.monotonic()<end:
        if predicate():return
        time.sleep(.005)
    raise AssertionError('Timed out')

class UITests(unittest.TestCase):
    def test_camera_and_video_use_complete_batches(self):
        original_cv2=ui.cv2
        ui.cv2=SimpleNamespace(VideoCapture=Capture,CAP_PROP_FPS=1,CAP_PROP_FRAME_COUNT=2,
            CAP_PROP_POS_FRAMES=3,COLOR_BGR2RGB=4,cvtColor=lambda x,c:x)
        records=[]
        def recognize(frames):
            records.append([int(f[0,0,0]) for f in frames])
            return 'lat_pulldown','pulling',Feature()
        runtime=SimpleNamespace(max_result_age_s=20,recognize=recognize,
            score=lambda *args:(.1,.2,'normal'),speech_line=lambda item:'Good control!',
            mean=Feature(),worker_context=lambda name:nullcontext())
        app,engine=ui.create_app(runtime,Path('/tmp/fitflow-test-logs'))
        callbacks={fn.fn.__name__:fn.fn for fn in app.fns.values() if callable(fn.fn)}
        request=SimpleNamespace(session_hash='test')
        try:
            initial=callbacks['native_poll']({},request)
            self.assertEqual(len(initial),3)
            self.assertIn('EXERCISE',initial[0]);self.assertIn('...',initial[0])
            self.assertIn('COACHING',initial[1])
            _,_,_,meta=callbacks['begin_camera'](request)
            buffer=io.BytesIO();Image.fromarray(np.zeros((8,8,3),dtype=np.uint8)).save(buffer,format='JPEG')
            jpeg='data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()
            packet=dict(kind='webcam',token=meta['token'],frames=[dict(seq=i,t=100+i*.2,
                elapsed=i*.2,jpeg=jpeg) for i in range(6)])
            callbacks['native_poll'](packet,request)
            wait_for(lambda:engine.reply is not None)
            self.assertEqual(engine.counts['vlm_calls'],1)
            self.assertEqual(engine.counts['prefill_features_reused'],1)
            self.assertEqual(len(records[-1]),6)
            callbacks['native_poll'](packet,request)
            self.assertEqual(engine.counts['frames_received'],6)
            view=callbacks['native_poll'](packet,request)
            self.assertIn('Good control!',view[1])
            for bad in ('MOTION STATUS','LATEST PHASE','Feedback follows','Waiting for a fresh'):
                self.assertNotIn(bad,view[0]+view[1])
            callbacks['stop_source'](request)
            callbacks['native_poll'](packet,request)
            self.assertFalse(engine.active)
            _,_,_,meta=callbacks['begin_upload']('/tmp/example.mp4',request)
            packet=dict(token=meta['token'],matched=True,position=1.,paused=False,
                        seeking=False,ready=True,seek_id=0)
            callbacks['native_poll'](packet,request)
            wait_for(lambda:engine.counts.get('video_complete_batches',0)>=1 and engine.counts.get('vlm_calls',0)>=1)
            self.assertEqual(records[-1],[0,6,12,18,24,30])
            packet.update(position=2.0,seek_id=1)
            callbacks['native_poll'](packet,request)
            wait_for(lambda:records[-1][-1]==60)
            packet['paused']=True;callbacks['native_poll'](packet,request)
            self.assertFalse(engine.active)
        finally:
            app.fitflow_close()
            for thread in engine.threads:thread.join(1)
            ui.cv2=original_cv2
