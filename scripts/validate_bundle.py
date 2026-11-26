"""CPU-only preprocessing and DAE shape check; not an accuracy evaluation."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fitflow.bundle import download_bundle,validate_bundle,bundle_path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-dir',type=Path)
    args=parser.parse_args()
    root=args.bundle_dir or download_bundle()
    cfg=validate_bundle(root)
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from fitflow.models import load_detector
    processor=AutoProcessor.from_pretrained(str(bundle_path(root,cfg['processor_path'])),
        local_files_only=True,trust_remote_code=False)
    images=[Image.new('RGB',(224,224),(80,80,80)) for _ in range(6)]
    message=[{'role':'user','content':[{'type':'image','image':im} for im in images]+
             [{'type':'text','text':cfg['recognition']['prompt']}]}]
    chat=processor.apply_chat_template(message,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    inputs=processor(text=[chat],images=images,return_tensors='pt',padding=True)
    assert inputs['input_ids'].shape[0]==1 and inputs['image_grid_thw'].shape[0]==6
    assert torch.isfinite(inputs['pixel_values']).all()
    dae,mean,std,_,_=load_detector(root,cfg)
    ids=torch.tensor([[len(cfg['recognition']['exercise_ids']),len(cfg['recognition']['phase_ids'])]])
    with torch.inference_mode():y=dae(torch.zeros(1,mean.numel()),ids)
    assert y.shape==(1,mean.numel()) and torch.isfinite(y).all()
    print(json.dumps({'bundle':'checksums verified','processor':type(processor).__name__,
        'frames':6,'dae_output_shape':list(y.shape),'end_to_end_gpu_test':False},indent=2))

if __name__=='__main__':main()
