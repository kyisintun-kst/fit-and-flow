import time, json, math, traceback
from collections import deque, Counter
from threading import Thread, Condition, Event, RLock

SAMPLE_HZ = 5
WINDOW_FRAMES = 6
HOP_SAMPLES = 2
MAX_RESULT_AGE_S = 20.0
FEEDBACK_COOLDOWN_S = 2.5

class LatestSlot:
    """Capacity-one mailbox: overwrite pending work, never interrupt in-flight CUDA."""
    def __init__(self):
        self.condition = Condition()
        self.value = None
        self.closed = False
        self.dropped = 0

    def put(self, value):
        with self.condition:
            if self.closed:
                return
            self.dropped += int(self.value is not None)
            self.value = value
            self.condition.notify()

    def get(self):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.value is not None)
            value, self.value = self.value, None
            return value

    def clear(self):
        with self.condition:
            self.value = None

    def close(self):
        with self.condition:
            self.closed, self.value = True, None
            self.condition.notify_all()

class LiveEngine:
    """One active viewer/source, independent capture/front/DAE/feedback workers.

    Source IDs invalidate old in-flight outputs when replay/camera is switched.
    Dependencies are injectable so concurrency can be tested without a GPU.
    """
    def __init__(self, recognize_fn, score_fn, feedback_fn, stream_factory=None):
        self.recognize_fn = recognize_fn
        self.score_fn = score_fn
        self.feedback_fn = feedback_fn
        self.stream_factory = stream_factory
        self.lock = RLock()
        self.windows, self.features, self.feedback = [LatestSlot() for _ in range(3)]
        self.source_id = 0
        self.owner = None
        self.mode = 'idle'
        self.active = False
        self.closed = False
        self.source_stop = Event()
        self.ring = deque(maxlen=WINDOW_FRAMES)
        self.sample = 0
        self.last_sample_time = None
        self.preview = None
        self.decision = None
        self.reply = None
        self.source_s = 0.0
        self.eof = False
        self.busy = {'front': False, 'dae': False, 'feedback': False}
        self.counts = Counter()
        self.events = deque(maxlen=5000)
        self.error = ''
        self.source_thread = None
        self.threads = [Thread(target=self._worker, args=(name, fn), daemon=True)
                        for name, fn in [('front', self._front), ('dae', self._gate),
                                         ('feedback', self._feedback)]]
        for thread in self.threads:
            thread.start()

    def _record(self, event, **fields):
        with self.lock:
            self.events.append(dict(event=event, clock=time.time(), **fields))

    def start(self, mode, owner):
        with self.lock:
            if self.closed:
                raise RuntimeError('This inference engine has been closed.')
            if self.active and self.owner != owner:
                raise RuntimeError('Another browser session is using this GPU. Stop it first.')
            self.source_stop.set()
            self.source_stop = Event()
            self.source_id += 1
            self.owner, self.mode, self.active = owner, mode, True
            self.ring.clear()
            self.sample, self.last_sample_time = 0, None
            self.preview = self.decision = self.reply = None
            self.source_s, self.eof, self.error = 0.0, False, ''
            self.counts.clear()
            self.events.clear()
            for slot in (self.windows, self.features, self.feedback):
                slot.clear()
                slot.dropped = 0
            self.origin = time.monotonic()
            self._record('source_started', source_id=self.source_id, mode=mode)
            return self.source_id, self.source_stop

    def stop(self, owner):
        with self.lock:
            if self.owner not in (None, owner):
                raise RuntimeError('This is not your active session.')
            self.source_stop.set()
            self.active, self.mode = False, 'stopped'
            self.source_id += 1
            self.reply = None
            for slot in (self.windows, self.features, self.feedback):
                slot.clear()
            self._record('source_stopped')

    def valid(self, item):
        return self.active and item['source_id'] == self.source_id

    def ingest(self, rgb, source_s, source_id, stamp=None):
        stamp = time.monotonic() if stamp is None else stamp
        with self.lock:
            if not self.active or source_id != self.source_id:
                return
            self.preview, self.source_s = rgb, source_s
            self.counts['frames_received'] += 1
            gap = None if self.last_sample_time is None else stamp-self.last_sample_time
            if gap is not None and gap < 0.18:
                return
            # Do not fabricate duplicate frames after a disconnected webcam.
            if gap is not None and gap > 0.65:
                self.ring.clear()
                self.sample = 0
                self.counts['sampling_gap_resets'] += 1
            self.last_sample_time = stamp
            self.ring.append(rgb.copy())
            index = self.sample
            self.sample += 1
            if len(self.ring) == WINDOW_FRAMES and (index-WINDOW_FRAMES+1) % HOP_SAMPLES == 0:
                self.windows.put(dict(source_id=source_id, seq=index, source_s=source_s,
                                      created=stamp, frames=tuple(self.ring)))
                self.counts['windows_published'] += 1

    def webcam(self, rgb, owner):
        if rgb is None:
            return
        with self.lock:
            if not self.active or self.mode != 'webcam' or self.owner != owner:
                return
            sid, origin = self.source_id, self.origin
        self.ingest(rgb, time.monotonic()-origin, sid)

    def replay(self, path, owner, left=0., stop=None):
        # Validate before discarding the previous source.
        import cv2
        cap = cv2.VideoCapture(str(path))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        good = cap.isOpened() and math.isfinite(fps) and fps > 0 and total > 1
        cap.release()
        if not good:
            raise ValueError('Cannot decode this video. Upload an MP4/H.264 file.')
        duration = total/fps
        stop = duration if stop is None else min(float(stop), duration)
        if stop-float(left) < 1.05:
            raise ValueError('At least 1.05 seconds of video are needed for six frames.')
        sid, cancel = self.start('video', owner)
        self.source_thread = Thread(target=self._replay, args=(str(path),sid,cancel,
                                    float(left),stop,fps), daemon=True)
        self.source_thread.start()

    def _replay(self, path, sid, cancel, left, stop, fps):
        import cv2
        cap = cv2.VideoCapture(path)
        try:
            # Decoding and inference run independently. This reads the source on its
            # wall-clock timeline; it does not precompute predictions or pose caches.
            start_frame = round(left*fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            origin = time.monotonic()
            frame_index = start_frame
            while not cancel.is_set():
                source_s = frame_index/fps
                if source_s >= stop:
                    break
                target = origin+source_s-start_frame/fps
                if cancel.wait(max(0., target-time.monotonic())):
                    break
                lag = time.monotonic()-target
                if lag > 0.3:
                    frame_index = max(frame_index, int((time.monotonic()-origin+start_frame/fps)*fps))
                    if frame_index/fps >= stop:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    source_s = frame_index/fps
                ok, bgr = cap.read()
                if not ok:
                    break
                self.ingest(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), source_s, sid,
                            stamp=origin+source_s-start_frame/fps)
                frame_index += 1
            with self.lock:
                if sid == self.source_id:
                    self.eof = True
        except Exception as exc:
            with self.lock:
                if sid == self.source_id:
                    self.error = str(exc)
                    self.eof = True
        finally:
            cap.release()

    def _worker(self, name, fn):
        # Separate model instances: adapter toggling cannot race recognition.
        if self.stream_factory is None:
            fn()
        else:
            with self.stream_factory(name):
                fn()

    def _front(self):
        while (window := self.windows.get()) is not None:
            with self.lock:
                if not self.valid(window):
                    continue
                self.busy['front'] = True
            try:
                started = time.monotonic()
                ex, phase, feature = self.recognize_fn(window['frames'])
                item = {k:v for k,v in window.items() if k != 'frames'}
                item.update(exercise=ex, phase=phase, feature=feature,
                            vlm_s=time.monotonic()-started)
                with self.lock:
                    if not self.valid(item):
                        continue
                    self.counts['vlm_calls'] += 1
                    if ex is None or phase is None:
                        self.counts['invalid_recognition'] += 1
                        self.decision = dict(item, feature=None, status='uncertain')
                        self.reply = None
                    else:
                        self.features.put(item)
            except Exception as exc:
                self._failure(window, 'front', exc)
            finally:
                with self.lock:
                    self.busy['front'] = False

    def _gate(self):
        while (item := self.features.get()) is not None:
            with self.lock:
                if not self.valid(item):
                    continue
                self.busy['dae'] = True
            try:
                started = time.monotonic()
                value, threshold, status = self.score_fn(item['exercise'],item['phase'],item.pop('feature'))
                item.update(score=value, threshold=threshold, status=status,
                            dae_s=time.monotonic()-started)
                with self.lock:
                    if not self.valid(item):
                        continue
                    self.decision = item
                    self.counts['dae_calls'] += 1
                    self._record('decision', **item)
                    self.feedback.put(item)
            except Exception as exc:
                self._failure(item, 'dae', exc)
            finally:
                with self.lock:
                    self.busy['dae'] = False

    def fresh(self, item):
        with self.lock:
            d = self.decision
            return (self.valid(item) and d is not None
                    and time.monotonic()-item['created'] <= MAX_RESULT_AGE_S
                    and (d['exercise'], d['status']) == (item['exercise'],item['status'])
                    and (item['status'] != 'deviated' or d['phase'] == item['phase']))

    def _feedback(self):
        last_sent, last_route, last_sid = -math.inf, None, None
        while (item := self.feedback.get()) is not None:
            route = item['status'], item['exercise'], item['phase']
            if not self.fresh(item):
                continue
            if (last_sid == item['source_id'] and route == last_route
                    and time.monotonic()-last_sent < FEEDBACK_COOLDOWN_S):
                continue
            with self.lock:
                self.busy['feedback'] = True
            try:
                started = time.monotonic()
                text = self.feedback_fn(item)
                with self.lock:
                    if text and self.fresh(item):
                        self.reply = dict(item,text=text,feedback_s=time.monotonic()-started,
                                          end_to_end_s=time.monotonic()-item['created'],reply_id=time.time_ns())
                        self.counts[item['status']+'_messages'] += 1
                        self._record('feedback', **self.reply)
                        last_sent, last_route, last_sid = time.monotonic(), route, item['source_id']
                    elif self.valid(item):
                        self.counts['invalid_or_stale_messages'] += 1
            except Exception as exc:
                self._failure(item, 'feedback', exc)
            finally:
                with self.lock:
                    self.busy['feedback'] = False

    def _failure(self, item, stage, exc):
        with self.lock:
            if self.valid(item):
                self.error = f'{stage}: {type(exc).__name__}: {exc}'
                self.counts[stage+'_errors'] += 1
                if stage in ('front','dae'):
                    self.decision = None
                    self.reply = None
                self._record('error', stage=stage, message=self.error)
        traceback.print_exc()

    def snapshot(self, owner):
        with self.lock:
            if self.owner not in (None, owner):
                return dict(error='Another browser session is active.', mode='busy',
                            preview=None, decision=None, reply=None, counts={}, busy={})
            reply = self.reply if self.reply and self.fresh(self.reply) else None
            return dict(preview=self.preview, decision=self.decision, reply=reply,
                        active=self.active, mode=self.mode, source_s=self.source_s,
                        eof=self.eof, error=self.error, busy=dict(self.busy),
                        counts=dict(self.counts),
                        drops=dict(input=self.windows.dropped,features=self.features.dropped,
                                   feedback=self.feedback.dropped))

    def close(self):
        self.source_stop.set()
        with self.lock:
            self.closed, self.active = True, False
            self.source_id += 1
        for slot in (self.windows, self.features, self.feedback):
            slot.close()
        # Return promptly; current CUDA operations finish safely on their worker.

