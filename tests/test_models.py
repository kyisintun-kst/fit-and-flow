import unittest
from types import SimpleNamespace
import numpy as np
import torch
from fitflow.models import FitFlowRuntime,ConditionalDAE,linear_patch_projection

class Inputs(dict):
    def __getattr__(self,name):return self[name]
    def to(self,device):return self

class Processor:
    tokenizer=SimpleNamespace(pad_token_id=0,eos_token_id=1)
    def apply_chat_template(self,*args,**kwargs):return 'chat'
    def __call__(self,**kwargs):
        assert len(kwargs['images'])==6
        return Inputs(input_ids=torch.zeros(1,13,dtype=torch.long),attention_mask=torch.ones(1,13,dtype=torch.long))
    def batch_decode(self,*args,**kwargs):return ['{"x":0,"p":[0,0,0,0,0,0]}']

class HookModule:
    callback=None
    def register_forward_hook(self,fn):
        self.callback=fn
        return SimpleNamespace(remove=lambda:setattr(self,'callback',None))

class Model:
    def __init__(self):self.core=HookModule();self.calls=0;self.duplicate=False
    def get_base_model(self):return SimpleNamespace(model=self.core)
    def generate(self,**kwargs):
        self.calls+=1
        output=SimpleNamespace(last_hidden_state=torch.arange(26).reshape(1,13,2).float())
        self.core.callback(self.core,None,output)
        if self.duplicate:self.core.callback(self.core,None,output)
        return torch.zeros(1,15,dtype=torch.long)

class ModelTests(unittest.TestCase):
    def recognition_runtime(self):
        runtime=FitFlowRuntime.__new__(FitFlowRuntime)
        runtime.processor=Processor();runtime.recognizer=Model()
        runtime.device=torch.device('cpu');runtime.mean=torch.zeros(2)
        runtime.cfg={'recognition':{'prompt':'original six-frame prompt'}}
        runtime.exercise_names={0:'lat_pulldown'};runtime.phase_names={0:'pulling'}
        return runtime

    def test_same_generate_prefill_vector(self):
        runtime=self.recognition_runtime()
        exercise,phase,feature=runtime.recognize([np.zeros((2,2,3),dtype=np.uint8)]*6)
        self.assertEqual((exercise,phase),('lat_pulldown','pulling'))
        self.assertEqual(runtime.recognizer.calls,1)
        torch.testing.assert_close(feature,torch.tensor([24.,25.]))
        self.assertIsNone(runtime.recognizer.core.callback)

    def test_duplicate_prefill_rejected_and_hook_removed(self):
        runtime=self.recognition_runtime();runtime.recognizer.duplicate=True
        with self.assertRaises(RuntimeError):runtime.recognize([np.zeros((2,2,3),dtype=np.uint8)]*6)
        self.assertIsNone(runtime.recognizer.core.callback)

    def test_exactly_six_frames(self):
        runtime=self.recognition_runtime()
        with self.assertRaises(ValueError):runtime.recognize([np.zeros((2,2,3),dtype=np.uint8)]*5)
        self.assertEqual(runtime.recognizer.calls,0)

    def test_strict_threshold_comparison(self):
        runtime=FitFlowRuntime.__new__(FitFlowRuntime)
        runtime.exercise_ids={'lat_pulldown':0};runtime.phase_ids={'pulling':0}
        runtime.supported_exercises={'lat_pulldown'};runtime.supported_pairs={('lat_pulldown','pulling')}
        runtime.cfg={'features':{'standardized_clip':[-10.,10.]}}
        runtime.mean=torch.zeros(4);runtime.std=torch.ones(4)
        runtime.dae=ConditionalDAE(4,3,2,1,1).eval()
        runtime.global_threshold=0.;runtime.thresholds={}
        value,_,_=runtime.score('lat_pulldown','pulling',torch.zeros(4))
        runtime.thresholds['lat_pulldown']=value
        self.assertEqual(runtime.score('lat_pulldown','pulling',torch.zeros(4))[2],'normal')
        runtime.thresholds['lat_pulldown']=value-1e-6
        self.assertEqual(runtime.score('lat_pulldown','pulling',torch.zeros(4))[2],'deviated')

    def test_optional_projection_matches_cpu_convolution(self):
        class Vision(torch.nn.Module):
            def __init__(self):
                super().__init__();self.patch_embed=torch.nn.Module()
                self.patch_embed.proj=torch.nn.Conv3d(3,8,(2,4,4),stride=(2,4,4))
        model=Vision().eval();x=torch.randn(3,3,2,4,4)
        before=model.patch_embed.proj(x)
        linear_patch_projection(model)
        after=model.patch_embed.proj(x)
        torch.testing.assert_close(before,after,rtol=1e-4,atol=1e-5)
