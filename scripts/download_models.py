"""Download the frozen small bundle; original Qwen weights load at app startup."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fitflow.bundle import MODEL_REPO,MODEL_REVISION,download_bundle,validate_bundle

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',default=MODEL_REPO)
    parser.add_argument('--revision',default=MODEL_REVISION)
    parser.add_argument('--cache-dir')
    args=parser.parse_args()
    root=download_bundle(args.repo,args.revision,args.cache_dir)
    cfg=validate_bundle(root)
    print('Bundle downloaded and checksums verified:',root)
    print('Adapter:',cfg['adapter_sha'])
    print('Base model:',cfg['base_model_id'],'@',cfg['base_model_revision'])

if __name__=='__main__':main()
