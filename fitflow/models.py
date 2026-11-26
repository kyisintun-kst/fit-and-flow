"""One generation prefill supplies the feature used by the conditional DAE."""
import ast
import json
import math
import re
import types
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
from torch import nn
from PIL import Image

from .bundle import bundle_path, read_json, validate_bundle

PHASES = ('ascending','bottom','contracted','curling','descending','extended',
          'lifting','lowering','pressing','pulling','pushing','raising','returning',
          'standing','top','unknown','waiting')

COACH_RULES = 'You are an exercise coaching assistant. The input comes from upstream\nexercise, phase and deviation predictions, not ground truth. You cannot see the video.\nIf status is deviated, give one or two concise, concrete English sentences of\nexercise- and phase-specific technique guidance: explain how to perform the current\nstage with control, including relevant body positioning, coordination or movement\ndirection. Body regions may be mentioned naturally as guidance, but do not identify\nan error body part, invent an unobserved fault direction, diagnose injury, or claim\na specific fault was observed. Avoid vague advice such as \'maintain proper form\'\nwithout explaining what to do. Do not merely append a phase name to generic advice.\nMatch the action to the current stage; waiting allows setup/reset, and top/bottom\nallows controlled stabilization. Do not mention the model pipeline.\nReturn ONLY one JSON object with exactly coaching_phase and coaching.\nFor deviated, coaching_phase is the phase addressed by the sentence, using one of:\nascending, bottom, contracted, curling, descending, extended, lifting, lowering,\npressing, pulling, pushing, raising, returning, standing, top, unknown, waiting.\nFor normal return {"coaching_phase":null,"coaching":""}.\nNo markdown or additional fields.\nFor this live demo, give exactly one concise sentence of at most 18 words in the required JSON format.'

PRAISE_RULES = 'The exercise monitor judged the posture normal. Give one natural, encouraging\nEnglish sentence of at most eight words. Examples: Good posture! Good control on the way up!\nUse the movement phase when it is known. Do not invent faults, body details or measurements.\nReturn plain text only.'

LAT_FALLBACK = {'pulling': 'Pull your elbows down toward your sides while keeping your torso steady.', 'contracted': 'Pause with your elbows down and shoulders relaxed, without leaning farther back.', 'returning': 'Let the bar rise slowly as your elbows extend, keeping your torso steady.', 'waiting': 'Set your grip and sit upright before starting the next controlled pull.'}

class ConditionalDAE(nn.Module):
    def __init__(self, feature_dim, hidden, latent, exercise_count, phase_count):
        super().__init__()
        self.exercise_count, self.phase_count = exercise_count, phase_count
        condition_dim = exercise_count+phase_count+2
        self.encoder = nn.Sequential(nn.Linear(feature_dim+condition_dim,hidden),
            nn.GELU(),nn.Linear(hidden,latent))
        self.decoder = nn.Sequential(nn.Linear(latent+condition_dim,hidden),
            nn.GELU(),nn.Linear(hidden,feature_dim))

    def forward(self,x,ids):
        c = torch.cat((nn.functional.one_hot(ids[:,0],self.exercise_count+1),
                       nn.functional.one_hot(ids[:,1],self.phase_count+1)),dim=1).float()
        z = self.encoder(torch.cat((x,c),dim=1))
        return self.decoder(torch.cat((z,c),dim=1))

def load_detector(root,cfg):
    checkpoint = torch.load(bundle_path(root,cfg['detector']['checkpoint']),
                            map_location='cpu',weights_only=True)
    checks = {'adapter_sha':cfg['adapter_sha'],
              'feature_version':cfg['features']['version'],
              'feature_dim':cfg['features']['dimension'],
              'exercise_ids':cfg['recognition']['exercise_ids'],
              'phase_ids':cfg['recognition']['phase_ids'],'epoch':60}
    for key,expected in checks.items():
        if checkpoint[key] != expected:
            raise ValueError(f'DAE metadata mismatch: {key}')
    if 'prompt_sha' in checkpoint:
        import hashlib
        actual = hashlib.sha256(cfg['recognition']['prompt'].encode()).hexdigest()[:12]
        if checkpoint['prompt_sha'] != actual:
            raise ValueError('DAE prompt checksum mismatch')
    dae = ConditionalDAE(checkpoint['feature_dim'],checkpoint['config']['hidden'],
        checkpoint['config']['latent'],len(checkpoint['exercise_ids']),len(checkpoint['phase_ids']))
    dae.load_state_dict(checkpoint['weights'],strict=True)
    with np.load(bundle_path(root,cfg['detector']['scaler']),allow_pickle=False) as data:
        if str(data['adapter_sha']) != cfg['adapter_sha'] or str(data['feature_version']) != cfg['features']['version']:
            raise ValueError('DAE scaler metadata mismatch')
        mean = torch.from_numpy(data['mean'].astype(np.float32))
        std = torch.from_numpy(data['std'].astype(np.float32))
    if mean.numel()!=checkpoint['feature_dim'] or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std>0).all():
        raise ValueError('Invalid feature scaler')
    return dae.eval(),mean,std,set(checkpoint['supported_exercises']),{tuple(x) for x in checkpoint['supported_pairs']}

def linear_patch_projection(model):
    found = [(name,m) for name,m in model.named_modules()
             if name.endswith('patch_embed.proj') and isinstance(m,nn.Conv3d)]
    if len(found)!=1:
        raise ValueError(f'Expected one patch projection, found {len(found)}')
    name,layer = found[0]
    if getattr(layer,'_fitflow_linear_patch',False):return
    if not (layer.groups==1 and tuple(layer.stride)==tuple(layer.kernel_size)
            and tuple(layer.padding)==(0,0,0) and tuple(layer.dilation)==(1,1,1)
            and layer.padding_mode=='zeros'):
        raise ValueError('Unsupported patch convolution')
    x = torch.randn((2,layer.in_channels,*layer.kernel_size),generator=torch.Generator().manual_seed(42))
    w = layer.weight.detach().float().cpu()
    b = None if layer.bias is None else layer.bias.detach().float().cpu()
    torch.testing.assert_close(nn.functional.linear(x.flatten(1),w.flatten(1),b),
        nn.functional.conv3d(x,w,b,stride=layer.stride).flatten(1),rtol=1e-4,atol=1e-5)
    def forward(self,inputs):
        if inputs.ndim!=5 or tuple(inputs.shape[1:])!=(self.in_channels,*self.kernel_size):
            raise ValueError('Unexpected vision patch shape')
        y = nn.functional.linear(inputs.flatten(1),self.weight.flatten(1),self.bias)
        return y[:,:,None,None,None]
    layer._fitflow_original_forward = layer.forward
    layer.forward = types.MethodType(forward,layer)
    layer._fitflow_linear_patch = True

class FitFlowRuntime:
    def __init__(self,bundle,linear_patch=False,max_result_age_s=20.0):
        from transformers import AutoProcessor, AutoTokenizer, AutoModelForImageTextToText, BitsAndBytesConfig
        from peft import PeftModel
        if not torch.cuda.is_available():
            raise RuntimeError('The live VLM demo requires an NVIDIA CUDA GPU. Use validate_bundle.py for CPU checks.')
        self.root,self.cfg = bundle,validate_bundle(bundle)
        self.max_result_age_s = float(max_result_age_s)
        self.exercise_ids = self.cfg['recognition']['exercise_ids']
        self.phase_ids = self.cfg['recognition']['phase_ids']
        self.exercise_names = {v:k for k,v in self.exercise_ids.items()}
        self.phase_names = {v:k for k,v in self.phase_ids.items()}
        self.dae,self.mean,self.std,self.supported_exercises,self.supported_pairs = load_detector(bundle,self.cfg)
        thresholds = read_json(bundle_path(bundle,self.cfg['detector']['thresholds']))
        self.global_threshold = float(thresholds['global_threshold'])
        self.thresholds = {k:float(v) for k,v in thresholds['exercise_thresholds'].items()}
        if any(not math.isfinite(v) or v<0 for v in [self.global_threshold,*self.thresholds.values()]):
            raise ValueError('Invalid DAE threshold')
        self.device = torch.device('cuda:0')
        # Require native BF16 hardware. Turing/T4 uses FP16 rather than emulated BF16.
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0]>=8 and torch.cuda.is_bf16_supported() else torch.float16
        quant = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=self.dtype)
        base_id,revision = self.cfg['base_model_id'],self.cfg['base_model_revision']
        self.processor = AutoProcessor.from_pretrained(str(bundle_path(bundle,self.cfg['processor_path'])),
            local_files_only=True,trust_remote_code=False)
        self.feedback_tokenizer = AutoTokenizer.from_pretrained(base_id,revision=revision,trust_remote_code=False)
        def load(eager=False):
            extra = {'attn_implementation':'eager'} if eager else {}
            base = AutoModelForImageTextToText.from_pretrained(base_id,revision=revision,
                quantization_config=quant,device_map={'':0},dtype=self.dtype,
                trust_remote_code=False,**extra)
            return PeftModel.from_pretrained(base,str(bundle_path(bundle,self.cfg['adapter_path'])),is_trainable=False).eval()
        self.recognizer = load()
        self.feedback_vlm = load(eager=True)
        if linear_patch:
            linear_patch_projection(self.recognizer)
            linear_patch_projection(self.feedback_vlm)
        torch.cuda.synchronize()

    @contextmanager
    def worker_context(self,name):
        if name=='dae':
            yield
        else:
            stream = torch.cuda.Stream(device=self.device,priority=-1 if name=='feedback' else 0)
            stream.wait_stream(torch.cuda.default_stream(self.device))
            with torch.cuda.stream(stream):yield
            stream.synchronize()

    def parse_recognition(self,raw):
        text = re.sub(r'<think>.*?</think>','',str(raw),flags=re.S)
        match = re.search(r'\{[\s\S]*?\}',text)
        if not match:raise ValueError('No recognition JSON')
        try:obj = json.loads(match.group(0))
        except json.JSONDecodeError:obj = ast.literal_eval(match.group(0))
        if not isinstance(obj,dict):raise ValueError('Recognition must be a dict')
        x,p = int(obj['x']),obj['p']
        if x not in self.exercise_names or not isinstance(p,(list,tuple)) or len(p)!=6:
            raise ValueError('Invalid recognition IDs')
        p = [int(v) for v in p]
        if any(v not in self.phase_names for v in p):raise ValueError('Invalid phase IDs')
        return self.exercise_names[x],self.phase_names[p[-1]]

    @torch.inference_mode()
    def recognize(self,frames):
        if len(frames)!=6:raise ValueError('Exactly six RGB frames are required')
        images = [Image.fromarray(frame) for frame in frames]
        messages = [{'role':'user','content':[{'type':'image','image':im} for im in images]+
                    [{'type':'text','text':self.cfg['recognition']['prompt']}]}]
        chat = self.processor.apply_chat_template(messages,tokenize=False,
            add_generation_prompt=True,enable_thinking=False)
        inputs = self.processor(text=[chat],images=images,return_tensors='pt',padding=True).to(self.device)
        length = inputs.input_ids.shape[-1]
        if inputs.input_ids.shape[0]!=1 or not inputs.attention_mask.eq(1).all():
            raise ValueError('Expected a single unpadded prompt')
        hidden,captures = None,0
        def capture(_module,_args,output):
            nonlocal hidden,captures
            state = output.last_hidden_state
            if state.shape[:2]==(1,length):
                captures+=1
                hidden=state[0,-1].detach().to(torch.float16).clone()
        hook = self.recognizer.get_base_model().model.register_forward_hook(capture)
        tokenizer = self.processor.tokenizer
        try:
            generated = self.recognizer.generate(**inputs,max_new_tokens=64,
                do_sample=False,use_cache=True,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id)
        finally:hook.remove()
        if captures!=1 or hidden is None:
            raise RuntimeError(f'Expected exactly one generation prefill capture, got {captures}')
        feature=hidden.cpu().float()
        if feature.ndim!=1 or feature.numel()!=self.mean.numel() or not torch.isfinite(feature).all():
            raise ValueError('Invalid captured prefill vector')
        raw=self.processor.batch_decode(generated[:,length:],skip_special_tokens=True,
                                       clean_up_tokenization_spaces=False)[0]
        try:exercise,phase=self.parse_recognition(raw)
        except (ValueError,KeyError,TypeError,SyntaxError,OverflowError):exercise,phase=None,None
        return exercise,phase,feature

    @torch.inference_mode()
    def score(self,exercise,phase,feature):
        ex=self.exercise_ids[exercise] if exercise in self.supported_exercises else len(self.exercise_ids)
        ph=self.phase_ids[phase] if (exercise,phase) in self.supported_pairs else len(self.phase_ids)
        ids=torch.tensor([[ex,ph]],dtype=torch.long)
        lo,hi=self.cfg['features']['standardized_clip']
        x=((feature-self.mean)/self.std).clamp(lo,hi).unsqueeze(0)
        value=float((self.dae(x,ids)-x).square().mean())
        if not math.isfinite(value):raise ValueError('Nonfinite DAE score')
        cutoff=self.thresholds.get(exercise,self.global_threshold)
        return value,cutoff,'deviated' if value>cutoff else 'normal'

    @torch.inference_mode()
    def speech_line(self,item):
        exercise,phase,status=(item[k] for k in ('exercise','phase','status'))
        tokenizer=self.feedback_tokenizer
        prompt=tokenizer.apply_chat_template([
            {'role':'system','content':COACH_RULES if status=='deviated' else PRAISE_RULES},
            {'role':'user','content':json.dumps(dict(exercise=exercise,phase=phase,status=status))}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=tokenizer(prompt,return_tensors='pt',add_special_tokens=False).to(self.device)
        route=self.feedback_vlm.disable_adapter() if status=='deviated' else nullcontext()
        with route:
            generated=self.feedback_vlm.generate(**inputs,max_new_tokens=72 if status=='deviated' else 24,
                do_sample=False,use_cache=True,pad_token_id=tokenizer.eos_token_id)
        raw=tokenizer.decode(generated[0,inputs.input_ids.shape[-1]:],skip_special_tokens=True).strip()
        raw=re.sub(r'<think>.*?</think>','',raw,flags=re.S).strip()
        if status=='normal':
            if not raw or any(c in raw for c in '{}[]<>'):
                return f'Good control during {phase.replace("_"," ")}!' if phase not in ('unknown','waiting') else 'Good posture!'
            return raw.splitlines()[0].strip(' "`')[:100]
        decoder=json.JSONDecoder()
        for match in re.finditer(r'\{',raw):
            try:obj,_=decoder.raw_decode(raw[match.start():])
            except json.JSONDecodeError:continue
            if isinstance(obj,dict) and set(obj)=={'coaching_phase','coaching'} and obj['coaching_phase']==phase and isinstance(obj['coaching'],str):
                line=obj['coaching'].strip()
                if line:return line
        return LAT_FALLBACK.get(phase,'') if exercise=='lat_pulldown' else ''
