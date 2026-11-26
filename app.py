"""Run the Fit&Flow single-GPU inference demo."""
import argparse
import os
import secrets
import tempfile
import time
from pathlib import Path
from fitflow.bundle import MODEL_REPO, MODEL_REVISION

def main():
    parser=argparse.ArgumentParser(description='Fit&Flow · six-frame RGB exercise coaching')
    parser.add_argument('--model-repo',default=MODEL_REPO)
    parser.add_argument('--model-revision',default=MODEL_REVISION)
    parser.add_argument('--bundle-dir',type=Path,help='Use an already downloaded model bundle')
    parser.add_argument('--cache-dir',type=Path)
    parser.add_argument('--share',action='store_true',help='Create a password-protected Gradio HTTPS share URL')
    parser.add_argument('--server-name',default='127.0.0.1')
    parser.add_argument('--port',type=int,default=7860)
    parser.add_argument('--log-dir',type=Path,default=Path(tempfile.gettempdir())/'fitflow-sessions')
    parser.add_argument('--max-result-age',type=float,default=20.0)
    parser.add_argument('--linear-patch-embed',action='store_true',help='Opt-in equivalent-math patch projection; small numerical differences are possible')
    args=parser.parse_args()
    if args.max_result_age<=0:parser.error('--max-result-age must be positive')
    from fitflow.bundle import download_bundle
    from fitflow.models import FitFlowRuntime
    from fitflow.ui import create_app
    import fitflow.engine as engine_module
    engine_module.MAX_RESULT_AGE_S=args.max_result_age
    bundle=args.bundle_dir or download_bundle(args.model_repo,args.model_revision,args.cache_dir)
    print('Model bundle:',args.model_repo,'@',args.model_revision)
    runtime=FitFlowRuntime(bundle,linear_patch=args.linear_patch_embed,max_result_age_s=args.max_result_age)
    app,engine=create_app(runtime,args.log_dir)
    password=os.environ.get('FITFLOW_PASSWORD')
    if args.share and not password:
        password=secrets.token_urlsafe(12)
        print('Temporary demo login: demo | password:',password)
    elif password:
        print('Demo authentication enabled for user: demo')
    try:
        app.queue(default_concurrency_limit=4).launch(
            server_name=args.server_name,server_port=args.port,share=args.share,
            auth=('demo',password) if password else None,
            inline=False,prevent_thread_lock=True,
            css=app.fitflow_css,theme=__import__('gradio').themes.Soft(),
            allowed_paths=[str(args.log_dir.resolve())],show_error=True)
        # Keep the process/kernel alive in both a terminal and Colab %run.
        # Otherwise launch() can return in a notebook and close the engine immediately.
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print('Stopping Fit&Flow input and workers...')
    finally:
        app.fitflow_close()
        app.close()
        for thread in engine.threads:
            thread.join()

if __name__=='__main__':main()
