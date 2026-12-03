import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'scripts/live'), str(ROOT/'scripts/train')]
from run_live import GestureTracker

torch.set_num_threads(1)

class KnownLabels(torch.nn.Module):
    def forward(self, x):
        # Encode independently specified class labels as certain model logits.
        labels=x[:,0,:].long()
        return torch.nn.functional.one_hot(labels,3).permute(0,2,1).float()*20

def tracker(lookahead=0):
    t=GestureTracker.__new__(GestureTracker)
    t.model=KnownLabels();t.rate=16;t.mean=np.zeros(6);t.std=np.ones(6)
    t.min_length=8;t.merge_gap=4;t.context=253;t.lookahead=lookahead;t.keep=2400
    t.samples=np.zeros((0,6),np.float32);t.sample_offset=0
    t.labels=np.zeros(0,np.uint8);t.probabilities=np.zeros((0,3),np.float32)
    t.label_offset=0;t.finalized=0;t.emitted_until={1:-1,2:-1};t.events=[]
    return t

def samples(labels):
    x=np.zeros((len(labels),6),np.float32);x[:,0]=labels;return x

class StopTests(unittest.TestCase):
    def test_zero_lookahead_stop_closes_existing_tail(self):
        t=tracker();self.assertEqual(t.update(samples([0]*16+[1]*16)),[])
        found=t.update(samples([]),final=True)
        self.assertEqual([(e['type'],e['start'],e['end']) for e in found],[('bite',1.,2.)])

    def test_one_second_lookahead_flush(self):
        t=tracker(16);t.update(samples([0]*16+[1]*16))
        self.assertEqual(len(t.labels),16)
        self.assertEqual(len(t.update(samples([]),final=True)),1)
        self.assertEqual(len(t.labels),32)

    def test_shorter_than_lookahead_can_finalize(self):
        t=tracker(240);t.update(samples([0]*8+[2]*8))
        self.assertEqual(t.update(samples([]),final=True)[0]['type'],'sip')

    def test_no_duplicate_on_second_stop(self):
        t=tracker(16);t.update(samples([0]*16+[1]*16))
        self.assertEqual(len(t.update(samples([]),final=True)),1)
        self.assertEqual(t.update(samples([]),final=True),[])

    def test_too_short_event_not_counted(self):
        t=tracker(16);t.update(samples([0]*16+[1]*7))
        self.assertEqual(t.update(samples([]),final=True),[])

    def test_empty_stop(self):
        self.assertEqual(tracker().update(samples([]),final=True),[])

    def test_already_emitted_event_not_duplicated(self):
        t=tracker();self.assertEqual(len(t.update(samples([0]*16+[1]*16+[0]*16))),1)
        self.assertEqual(t.update(samples([]),final=True),[])



class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from deploy.server import app as server
        cls.server=server
        cls.client=TestClient(server.app)

    def setUp(self):
        self.server.SESSIONS.clear()

    def create(self, run=None):
        r=self.client.post('/sessions',json={'gesture_run':run or self.server.DEFAULT_GESTURE_RUN,'meal_run':None})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()['id']

    def test_unknown_session(self):
        self.assertEqual(self.client.get('/sessions/missing/state').status_code,404)

    def test_all_gesture_models_finish_once(self):
        for run in sorted(self.server.GESTURE_NAMES):
            with self.subTest(run=run):
                sid=self.create(run)
                payload={'time_s':(np.arange(48)/16).tolist(),'acc':np.zeros((48,3)).tolist(),'gyro':np.zeros((48,3)).tolist(),'gravity':np.tile([0,0,9.80665],(48,1)).tolist()}
                self.assertEqual(self.client.post('/push/'+sid,json=payload).status_code,200)
                stopped=self.client.post('/sessions/'+sid+'/stop').json()
                self.assertTrue(stopped['finished'])
                # The resampler keeps the last incomplete bin; Stop must label
                # every one of the 47 samples actually delivered to the model.
                self.assertEqual(self.server.SESSIONS[sid].gestures.finalized,47)
                again=self.client.post('/sessions/'+sid+'/stop').json()
                self.assertEqual(stopped['counts'],again['counts'])
                self.assertEqual(stopped['all_events'],again['all_events'])

    def test_empty_finished_session_rejects_replay(self):
        sid=self.create()
        self.client.post('/sessions/'+sid+'/stop')
        r=self.client.post('/sessions/'+sid+'/replay',files={'file':('sample.csv',b'ignored','text/csv')})
        self.assertEqual(r.status_code,409)

    def test_completed_replay_rejects_another_file(self):
        import time
        sid=self.create()
        csv='time_s,acc_x,acc_y,acc_z,gyro_x,gyro_y,gyro_z,grav_x,grav_y,grav_z\n'
        csv+=''.join(f'{i/16},0,0,0,0,0,0,0,0,9.80665\n' for i in range(48))
        r=self.client.post('/sessions/'+sid+'/replay?speed=0',files={'file':('sample.csv',csv.encode(),'text/csv')})
        self.assertEqual(r.status_code,200,r.text)
        deadline=time.monotonic()+10
        while self.server.SESSIONS[sid].replaying and time.monotonic()<deadline:
            time.sleep(.01)
        self.assertTrue(self.server.SESSIONS[sid].finished)
        self.assertIsNone(self.server.SESSIONS[sid].error)
        self.assertGreater(self.server.SESSIONS[sid].stream_end,2)
        self.assertGreater(len(self.server.SESSIONS[sid].gestures.labels),40)
        r=self.client.post('/sessions/'+sid+'/replay',files={'file':('sample.csv',csv.encode(),'text/csv')})
        self.assertEqual(r.status_code,409)

    def test_live_session_rejects_replay(self):
        sid=self.create()
        self.client.post('/push/'+sid,json={'payload':[]})
        r=self.client.post('/sessions/'+sid+'/replay',files={'file':('sample.csv',b'ignored','text/csv')})
        self.assertEqual(r.status_code,409)

if __name__=='__main__': unittest.main(verbosity=2)
