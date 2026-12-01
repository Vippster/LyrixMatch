"""Builds the Auto-Align helper (lyrix-align) and checks the result.

Run from the helper folder with Python 3.12 (64-bit):

    py -3.12 build_helper.py --setup      # once: makes .venv and installs the pinned libraries
    py -3.12 build_helper.py              # builds dist\\lyrix-align and runs its self-test
    py -3.12 build_helper.py --models     # also copies the speech + Demucs models into model\\
    py -3.12 build_helper.py --fetch-aligner --no-build   # once: downloads Qwen3-ForcedAligner (~1.8 GB)
    py -3.12 build_helper.py --setup-sofa --no-build      # EXPERIMENT: SOFA syllable/sound timing (~4 GB)
    py -3.12 build_helper.py --cpu        # with --setup: CPU-only PyTorch (smaller, no NVIDIA support)

The output layout is what main.js expects:
    helper\\dist\\lyrix-align\\lyrix-align.exe          (development: npm start)
    helper\\model\\whisper-turbo\\, helper\\model\\demucs\\hub\\checkpoints\\, helper\\model\\qwen3-forced-aligner\\
electron-builder copies both into <resources>\\helper and <resources>\\models for the installed app.
"""
import argparse
import json
import os
import re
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
ALIGNER_REPO = 'Qwen/Qwen3-ForcedAligner-0.6B'
ALIGNER_DIR = os.path.join(HERE, 'model', 'qwen3-forced-aligner')
SOFA_DIR = os.path.join(HERE, 'sofa')                 # experiment: own venv, SOFA code and model
SOFA_REPO = 'https://github.com/qiuqiao/SOFA'
SOFA_MODEL = 'Silasimo/SOFA-combined'                 # English, CC-BY-NC-SA-4.0 (personal use only)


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
    # Hold the versions the shipped helper was built with, so nothing below (qwen-asr pulls in
    # transformers and friends) quietly swaps PyTorch or numpy for another build.
    constraints = os.path.join(WORK, 'constraints.txt')
    os.makedirs(WORK, exist_ok=True)
    with open(constraints, 'w', encoding='utf-8') as f:
        f.write('\n'.join([torch, torchaudio, req['numpy']]) + '\n')
    run(pip + index + ['-c', constraints] + list(req.values()))
    print('\nSetup done. Now run:  py -3.12 build_helper.py')


def site_packages(py):
    return subprocess.check_output([py, '-c', 'import sysconfig; print(sysconfig.get_paths()["purelib"])'], text=True).strip()


def build():
    py = venv_python()
    if not os.path.exists(py):
        sys.exit('No build environment yet. Run:  py -3.12 build_helper.py --setup')
    out_dir = os.path.join(DIST, NAME)
    for old in (out_dir, out_dir + '.FAILED'):
        if os.path.isdir(old):
            shutil.rmtree(old)
    sp = site_packages(py)
    # nagisa (imported by qwen-asr) adds its own folder to sys.path and then imports its parts as
    # top-level modules (import prepro, import model, from tagger import Tagger). PyInstaller packs
    # them as nagisa.prepro etc., so ship the plain .py files in nagisa\\ where nagisa looks for them.
    nagisa_src = []
    for f in ('model.py', 'prepro.py', 'tagger.py', 'train.py', 'mecab_system_eval.py'):
        src = os.path.join(sp, 'nagisa', f)
        if os.path.isfile(src):
            nagisa_src += ['--add-data', f'{src}{os.pathsep}nagisa']
    run([py, '-m', 'PyInstaller', '--noconfirm', '--clean', '--onedir', '--console',
         '--name', NAME, '--distpath', DIST, '--workpath', WORK, '--specpath', WORK,
         '--paths', HERE,
         '--hidden-import', 'matcher', '--hidden-import', 'onsets',
         '--collect-data', 'faster_whisper',            # Silero VAD model shipped inside the package
         '--collect-submodules', 'demucs', '--collect-data', 'demucs',   # remote\\files.txt, *.yaml
         '--collect-binaries', 'ctranslate2',
         '--collect-all', 'av',
         '--collect-all', 'qwen_asr',                    # Qwen3-ForcedAligner code and its data files
         '--collect-submodules', 'transformers',         # transformers imports its parts lazily
         '--recursive-copy-metadata', 'qwen-asr',        # transformers checks its dependencies' versions
         # qwen-asr always imports nagisa (a Japanese word splitter), even for English. Its compiled
         # part (nagisa_utils.pyd) imports six.moves, which PyInstaller cannot see inside a .pyd,
         # and it loads its dictionary from nagisa\\data when imported.
         '--hidden-import', 'six', '--hidden-import', 'six.moves', '--hidden-import', 'gzip',
         '--collect-data', 'nagisa',
         *nagisa_src,
         '--hidden-import', 'logging', '--hidden-import', 'random', '--hidden-import', 'argparse',
         '--hidden-import', 'codecs', '--hidden-import', 'dynet', '--hidden-import', 'dynet_config',
         os.path.join(HERE, 'align.py')])
    # NVIDIA runtime for CTranslate2: align.add_cuda_library_paths() looks in <bundle>\\nvidia\\*\\bin
    internal = os.path.join(out_dir, '_internal')
    for pkg in NVIDIA_PKGS:
        src = os.path.join(sp, 'nvidia', pkg)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(internal, 'nvidia', pkg), dirs_exist_ok=True)
    return os.path.join(out_dir, NAME + ('.exe' if IS_WIN else ''))


def lock_out(exe, why):
    """A bundle that failed its checks is renamed to lyrix-align.FAILED, so the app (which looks
    for dist\\lyrix-align) can never pick it up by accident."""
    out_dir = os.path.dirname(exe)
    try:
        os.replace(out_dir, out_dir + '.FAILED')
        note = f'The broken build was renamed to {out_dir}.FAILED so the app will not use it.'
    except OSError:
        note = 'Delete dist\\lyrix-align before starting the app - this build does not work.'
    sys.exit(f'{why}\n{note}')


def selftest(exe):
    print('\nSelf-test of the finished bundle...', flush=True)
    p = subprocess.run([exe, '--selftest'], capture_output=True, text=True, encoding='utf-8', timeout=600)
    lines = [l for l in p.stdout.splitlines() if l.strip().startswith('{')]
    if not lines:
        lock_out(exe, f'Self-test printed nothing.\n{p.stderr[-3000:]}')
    report = json.loads(lines[-1])
    if not report.get('ok'):
        for mod, err in report.get('errors', {}).items():
            print(f'  {mod}: {err}')
        lock_out(exe, 'Self-test FAILED - the bundle cannot load everything it needs.')
    probe = subprocess.run([exe, '--probe'], capture_output=True, text=True, encoding='utf-8', timeout=600)
    print('Self-test passed.', probe.stdout.strip().splitlines()[-1] if probe.stdout.strip() else '')
    if os.path.isfile(os.path.join(ALIGNER_DIR, 'config.json')):
        print('\nQwen3 aligner check (loads the model and aligns a test clip)...', flush=True)
        p = subprocess.run([exe, '--qwen-check', ALIGNER_DIR], capture_output=True, text=True, encoding='utf-8', timeout=900)
        lines = [l for l in p.stdout.splitlines() if l.strip().startswith('{')]
        report = json.loads(lines[-1]) if lines else {'ok': False, 'error': p.stderr[-3000:] or 'printed nothing'}
        if not report.get('ok'):
            lock_out(exe, f"Qwen3 aligner check FAILED: {report.get('error', report)}")
        print(f"Qwen3 aligner check passed on {report.get('device')}: {report.get('words')}")
    else:
        print('\n(No Qwen3 aligner model in model\\qwen3-forced-aligner yet - skipped its check. '
              'Get it with: py -3.12 build_helper.py --fetch-aligner --no-build)')


def copy_models(app_resources):
    """Copies the models from an installed copy of the app (they are not kept in git)."""
    src = os.path.join(app_resources, 'models')
    if not os.path.isdir(src):
        sys.exit(f'No models folder at {src}. Pass --app-resources pointing at the installed app\'s resources folder.')
    dst = os.path.join(HERE, 'model')
    for sub in ('whisper-turbo', 'demucs'):
        print(f'Copying {sub} ...', flush=True)
        shutil.copytree(os.path.join(src, sub), os.path.join(dst, sub), dirs_exist_ok=True)


def fetch_aligner():
    """Downloads Qwen3-ForcedAligner-0.6B into model\\qwen3-forced-aligner (kept out of git)."""
    py = venv_python()
    if not os.path.exists(py):
        sys.exit('No build environment yet. Run:  py -3.12 build_helper.py --setup')
    print(f'Downloading {ALIGNER_REPO} to {ALIGNER_DIR} ...', flush=True)
    code = ('from huggingface_hub import snapshot_download; '
            f'snapshot_download(repo_id={ALIGNER_REPO!r}, local_dir={ALIGNER_DIR!r})')
    run([py, '-c', code])
    print('Done.')


def setup_sofa(cpu):
    """EXPERIMENT: a separate environment for SOFA in helper\\sofa (its own .venv, the SOFA code
    and the English model), so its requirements can never disturb the main build."""
    if sys.version_info[:2] != (3, 12):
        sys.exit(f'Use Python 3.12 (this is {sys.version.split()[0]}).')
    git = shutil.which('git')
    if not git:
        sys.exit('git is needed to download SOFA. Install Git for Windows and try again.')
    os.makedirs(SOFA_DIR, exist_ok=True)
    repo = os.path.join(SOFA_DIR, 'SOFA')
    if not os.path.isfile(os.path.join(repo, 'infer.py')):
        run([git, 'clone', '--depth', '1', SOFA_REPO, repo])
    venv = os.path.join(SOFA_DIR, '.venv')
    py = os.path.join(venv, 'Scripts', 'python.exe') if IS_WIN else os.path.join(venv, 'bin', 'python')
    if not os.path.exists(py):
        run([sys.executable, '-m', 'venv', venv])
    req = pinned()
    torch, torchaudio = req['torch'], req['torchaudio']
    if cpu:
        torch, torchaudio = torch.split('+')[0], torchaudio.split('+')[0]
        index = ['--index-url', 'https://download.pytorch.org/whl/cpu']
    else:
        index = ['--extra-index-url', TORCH_INDEX]
    pip = [py, '-m', 'pip', 'install', '--upgrade']
    run(pip + ['pip', 'wheel'])
    run(pip + index + [torch])
    run(pip + index + ['--no-deps', torchaudio])
    # Keep the CUDA PyTorch: SOFA's own requirements must not replace it.
    constraints = os.path.join(SOFA_DIR, 'constraints.txt')
    with open(constraints, 'w', encoding='utf-8') as f:
        f.write(torch + '\n' + torchaudio + '\n')
    sofa_req = os.path.join(repo, 'requirements.txt')
    if os.path.isfile(sofa_req):
        # SOFA pins 2023-era versions (numpy~=1.24, librosa<0.10, pandas~=2.0 ...) that have no
        # builds for Python 3.12. Its inference code works with current versions (keyword-style
        # librosa calls, no removed numpy aliases; pandas/matplotlib are only used for training),
        # so take the package names and let pip pick versions that exist for 3.12.
        # torch/torchaudio are already installed above.
        keep_pins = {'einops', 'lightning'}
        names = []
        for line in open(sofa_req, encoding='utf-8').read().splitlines():
            line = line.split('#', 1)[0].strip()
            if not line or line.startswith('-'):
                continue
            name = re.split(r'[<>=~!;\[ ]', line, 1)[0].strip()
            if name.lower().startswith('torch'):
                continue
            names.append(line if name.lower() in keep_pins else name)
        if names:
            run(pip + index + ['-c', constraints] + names)
    run(pip + index + ['-c', constraints, req['demucs'], req['av'], 'cmudict', 'huggingface_hub', 'numpy'])
    model_dir = os.path.join(SOFA_DIR, 'model')
    print(f'Downloading {SOFA_MODEL} (~1.2 GB) to {model_dir} ...', flush=True)
    run([py, '-c', f'from huggingface_hub import snapshot_download; snapshot_download(repo_id={SOFA_MODEL!r}, local_dir={model_dir!r})'])
    print('\nSOFA experiment ready. In the app: Word View -> "SOFA (experimental)".')
    print('Note: the English SOFA model is licensed CC-BY-NC-SA-4.0 (non-commercial).')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--setup', action='store_true', help='create .venv and install the pinned libraries')
    ap.add_argument('--cpu', action='store_true', help='with --setup: CPU-only PyTorch')
    ap.add_argument('--models', action='store_true', help='copy the models from the installed app into model\\')
    ap.add_argument('--app-resources', default=os.path.join(HERE, '..', '..', 'resources'),
                    help='the installed app\'s resources folder (default: ..\\..\\resources)')
    ap.add_argument('--fetch-aligner', action='store_true', help='download the Qwen3 word-aligner model into model\\')
    ap.add_argument('--setup-sofa', action='store_true', help='EXPERIMENT: set up SOFA (syllable/sound timing) in sofa\\')
    ap.add_argument('--no-build', action='store_true', help='skip the PyInstaller build')
    args = ap.parse_args()
    if args.setup:
        return setup(args.cpu)
    if args.models:
        copy_models(os.path.abspath(args.app_resources))
    if args.fetch_aligner:
        fetch_aligner()
    if args.setup_sofa:
        setup_sofa(args.cpu)
    if not args.no_build:
        selftest(build())


if __name__ == '__main__':
    main()
