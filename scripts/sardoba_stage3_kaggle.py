"""Run Stage 3 in an isolated Kaggle environment and always archive diagnostics."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import zipfile


def main():
    root = Path('/kaggle/working')
    repo = Path(__file__).resolve().parents[1]
    output = root/'sardoba_stage3_results'
    output.mkdir(parents=True,exist_ok=True)
    environment = Path('/tmp/sardoba-stage3-env')
    python = environment/'bin/python'
    zip_path = root/'sardoba_stage3.zip'
    log = output/'run.log'
    failure = None
    try:
        requirements = ['insardev==2026.12.12','insardev-toolkit==2026.12.12',
                        'rioxarray','netCDF4','dask[distributed]','matplotlib','pandas','scipy','pytest']
        with log.open('a',encoding='utf-8') as file:
            def stream(command,env=None):
                print(command,flush=True)
                with subprocess.Popen(command,cwd=repo,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                      text=True,bufsize=1,env=env) as process:
                    for line in process.stdout:
                        print(line,end='',flush=True)
                        file.write(line)
                        file.flush()
                    if process.wait():
                        raise subprocess.CalledProcessError(process.returncode,command)

            # A failed ensurepip can leave bin/python behind. Recreate the
            # environment metadata without bootstrapping pip inside the venv.
            stream([sys.executable, '-m', 'venv', '--without-pip', str(environment)])
            stream([sys.executable, '-m', 'pip', '--python', str(python),
                    'install', '--progress-bar', 'off', *requirements])
            env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',
                       PYTHONPATH=os.pathsep.join([str(repo/'scripts'),str(repo/'src')]))
            stream([str(python),'-c','import insardev, insardev_toolkit, matplotlib, rioxarray, xarray, scipy'],env)
            stream([str(python),'-m','pytest','-q','tests/test_sardoba_stage3.py'],env)
            stream([str(python),'-u','scripts/sardoba_stage3.py','run','--out',str(output)],env)
    except Exception:
        failure = traceback.format_exc()
        (output/'ERROR.txt').write_text(failure)
    else:
        (output/'ERROR.txt').unlink(missing_ok=True)
    paths = sorted(p for p in output.rglob('*') if p.is_file() and p.name!='SHA256SUMS')
    with (output/'SHA256SUMS').open('w') as manifest:
        for path in paths:
            with path.open('rb') as f:
                digest = hashlib.file_digest(f,'sha256').hexdigest()
            manifest.write(f'{digest}  {path.relative_to(output)}\n')
    pending = zip_path.with_suffix('.tmp')
    with zipfile.ZipFile(pending,'w',zipfile.ZIP_DEFLATED,allowZip64=True) as archive:
        for path in [*paths,output/'SHA256SUMS']:
            archive.write(path,path.relative_to(output))
    shutil.move(pending,zip_path)
    print(f'{zip_path} ({zip_path.stat().st_size/2**20:.1f} MiB)',flush=True)
    if failure:
        raise RuntimeError(failure)
    print((output/'status.json').read_text(),flush=True)


if __name__=='__main__':
    main()
