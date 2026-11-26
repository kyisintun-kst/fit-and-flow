import time, unittest
from threading import Event
from fitflow.engine import LatestSlot, LiveEngine

class Frame:
    def __init__(self, value): self.value = value
    def copy(self): return self

def wait_for(predicate, timeout=3):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        if predicate(): return
        time.sleep(.005)
    raise AssertionError('Timed out')

class EngineTests(unittest.TestCase):
    def test_latest_slot(self):
        box=LatestSlot()
        for i in range(100): box.put(i)
        self.assertEqual(box.get(),99)
        self.assertEqual(box.dropped,99)
        box.close()
        self.assertIsNone(box.get())

    def test_input_and_feedback_remain_independent(self):
        started,release,feedback_started,feedback_release= [Event() for _ in range(4)]
        calls=[]
        def front(frames):
            calls.append(frames[-1].value)
            if len(calls)==1:
                started.set();release.wait(3)
            return 'lat_pulldown','pulling',0
        def back(item):
            feedback_started.set();feedback_release.wait(3)
            return 'Good control!'
        engine=LiveEngine(front,lambda *a:(.1,.2,'normal'),back)
        sid,_=engine.start('webcam','test')
        origin=time.monotonic()-6
        try:
            for i in range(6): engine.ingest(Frame(i),i*.2,sid,origin+i*.2)
            self.assertTrue(started.wait(1))
            for i in range(6,30): engine.ingest(Frame(i),i*.2,sid,origin+i*.2)
            self.assertEqual(engine.counts['frames_received'],30)
            self.assertGreater(engine.windows.dropped,0)
            release.set()
            self.assertTrue(feedback_started.wait(1))
            wait_for(lambda:len(calls)>=2)
            self.assertEqual(calls[1],29)
            for i in range(30,34): engine.ingest(Frame(i),i*.2,sid,origin+i*.2)
            wait_for(lambda:len(calls)>=3)
            self.assertEqual(calls[-1],33)
            feedback_release.set()
            wait_for(lambda:engine.reply is not None)
        finally:
            release.set();feedback_release.set();engine.close()
            for thread in engine.threads:thread.join(2)

    def test_source_switch_discards_old_inflight(self):
        started,release=Event(),Event()
        def front(frames):
            started.set();release.wait(2)
            return 'lat_pulldown','pulling',0
        engine=LiveEngine(front,lambda *a:(.1,.2,'normal'),lambda d:'Good control!')
        sid,_=engine.start('webcam','test')
        try:
            for i in range(6):engine.ingest(Frame(i),i*.2,sid,time.monotonic()+i*.2)
            self.assertTrue(started.wait(1))
            new_sid,_=engine.start('webcam','test')
            self.assertNotEqual(new_sid,sid)
            release.set()
            wait_for(lambda:not engine.busy['front'])
            self.assertIsNone(engine.decision)
            self.assertIsNone(engine.reply)
            engine.ingest(Frame(100),0,sid)
            self.assertEqual(engine.counts['frames_received'],0)
        finally:
            release.set();engine.close()
            for thread in engine.threads:thread.join(2)

    def test_capture_gap_resets_ring(self):
        engine=LiveEngine(lambda x:('lat_pulldown','pulling',0),lambda *a:(.1,.2,'normal'),lambda d:'ok')
        sid,_=engine.start('webcam','test')
        try:
            for i in range(5):engine.ingest(Frame(i),i*.2,sid,10+i*.2)
            engine.ingest(Frame(6),2,sid,12)
            self.assertEqual(len(engine.ring),1)
            self.assertEqual(engine.counts['windows_published'],0)
        finally:
            engine.close()
            for thread in engine.threads:thread.join(2)

if __name__=='__main__':unittest.main()
