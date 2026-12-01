"""Builds the Auto-Align helper (lyrix-align) and checks the result.

Run from the helper folder with Python 3.12 (64-bit):

    py -3.12 build_helper.py --setup      # once: makes .venv and installs the pinned libraries
    py -3.12 build_helper.py              # builds dist\\lyrix-align and runs its self-test
    py -3.12 build_helper.py --models     # also copies the speech + Demucs models into model\\
    py -3.12 build_helper.py --cpu        # with --setup: CPU-only PyTorch (smaller, no NVIDIA support)

The output layout is what main.js expects:
    helper\\dist\\lyrix-align\\lyrix-align.exe          (development: npm start)
    helper\\model\\whisper-turbo\\, helper\\model\\demucs\\hub\\checkpoints\\
electron-builder copies both into <resources>\\helper and <resources>\\models for the installed app.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(HERE, '.venv')
DIST = os.path.join(HERE, 'dist')
WORK = os.path.join(HERE, 'build')
NAME = 'lyrix-align'
IS_WIN = os.name == 'nt'
TORCH_INDEX = 'https://download.pytorch.org/whl/cu126'
NVIDIA_PKGS = ('cublas', 'cudnn', 'cuda_nvrtc')


def venv_python():
    return os.path.join(VENV, 'Scripts', 'python.exe') if IS_WIN else os.path.join(VENV, 'bin', 'python')


def run(cmd, **kw):
    print('>', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def pinned():
    """requirements.txt -> {name: spec line}."""
    out = {}
    with open(os.path.join(HERE, 'requirements.txt'), encoding='utf-8') as f:
        for line in f:
            line = line.split('#', 1)[0].strip()
            if line:
                out[line.split('==')[0].lower()] = line
    return out


def setup(cpu):
    if sys.version_info[:2] != (3, 12):
        sys.exit(f'Use Python 3.12 (this is {sys.version.split()[0]}). The shipped helper was built with 3.12.')
    if not os.path.exists(venv_python()):
        run([sys.executable, '-m', 'venv', VENV])
    py, req = venv_python(), pinned()
    pip = [py, '-m', 'pip', 'install', '--upgrade']
    run(pip + ['pip', 'wheel'])
    torch, torchaudio = req.pop('torch'), req.pop('torchaudio')
    if cpu:
        torch, torchaudio = torch.split('+')[0], torchaudio.split('+')[0]
        for k in [k for k in req if k.startswith('nvidia-')]:
            req.pop(k)
        index = ['--index-url', 'https://download.pytorch.org/whl/cpu']
    else:
        index = ['--extra-index-url', TORCH_INDEX]
    run(pip + index + [torch])
    run(pip + index + ['--no-deps', torchaudio])
    run(pip + list(req.values()))
    print('\nSetup done. Now run:  py -3.12 build_helper.py')


def site_packages(py):
    return subprocess.check_output([py, '-c', 'import sysconfig; print(sysconfig.get_paths()["purelib"])'], text=True).strip()


def build():
    py = venv_python()
    if not os.path.exists(py):
        sys.exit('No build environment yet. Run:  py -3.12 build_helper.py --setup')
    out_dir = os.path.join(DIST, NAME)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    run([py, '-m', 'PyInstaller', '--noconfirm', '--clean', '--onedir', '--console',
         '--name', NAME, '--distpath', DIST, '--workpath', WORK, '--specpath', WORK,
         '--paths', HERE,
         '--hidden-import', 'matcher', '--hidden-import', 'onsets',
         '--collect-data', 'faster_whisper',            # Silero VAD model shipped inside the package
         '--collect-submodules', 'demucs', '--collect-data', 'demucs',   # remote\\files.txt, *.yaml
         '--collect-binaries', 'ctranslate2',
         '--collect-all', 'av',
         os.path.join(HERE, 'align.py')])
    # NVIDIA runtime for CTranslate2: align.add_cuda_library_paths() looks in <bundle>\\nvidia\\*\\bin
    sp = site_packages(py)
    internal = os.path.join(out_dir, '_internal')
    for pkg in NVIDIA_PKGS:
        src = os.path.join(sp, 'nvidia', pkg)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(internal, 'nvidia', pkg), dirs_exist_ok=True)
    return os.path.join(out_dir, NAME + ('.exe' if IS_WIN else ''))


def selftest(exe):
    print('\nSelf-test of the finished bundle...', flush=True)
    p = subprocess.run([exe, '--selftest'], capture_output=True, text=True, encoding='utf-8', timeout=600)
    lines = [l for l in p.stdout.splitlines() if l.strip().startswith('{')]
    if not lines:
        sys.exit(f'Self-test printed nothing.\n{p.stderr[-3000:]}')
    report = json.loads(lines[-1])
    if not report.get('ok'):
        for mod, err in report.get('errors', {}).items():
            print(f'  {mod}: {err}')
        sys.exit('Self-test FAILED - the bundle cannot load everything it needs.')
    probe = subprocess.run([exe, '--probe'], capture_output=True, text=True, encoding='utf-8', timeout=600)
    print('Self-test passed.', probe.stdout.strip().splitlines()[-1] if probe.stdout.strip() else '')


def copy_models(app_resources):
    """Copies the models from an installed copy of the app (they are not kept in git)."""
    src = os.path.join(app_resources, 'models')
    if not os.path.isdir(src):
        sys.exit(f'No models folder at {src}. Pass --app-resources pointing at the installed app\'s resources folder.')
    dst = os.path.join(HERE, 'model')
    for sub in ('whisper-turbo', 'demucs'):
        print(f'Copying {sub} ...', flush=True)
        shutil.copytree(os.path.join(src, sub), os.path.join(dst, sub), dirs_exist_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--setup', action='store_true', help='create .venv and install the pinned libraries')
    ap.add_argument('--cpu', action='store_true', help='with --setup: CPU-only PyTorch')
    ap.add_argument('--models', action='store_true', help='copy the models from the installed app into model\\')
    ap.add_argument('--app-resources', default=os.path.join(HERE, '..', '..', 'resources'),
                    help='the installed app\'s resources folder (default: ..\\..\\resources)')
    ap.add_argument('--no-build', action='store_true', help='skip the PyInstaller build')
    args = ap.parse_args()
    if args.setup:
        return setup(args.cpu)
    if args.models:
        copy_models(os.path.abspath(args.app_resources))
    if not args.no_build:
        selftest(build())


if __name__ == '__main__':
    main()
