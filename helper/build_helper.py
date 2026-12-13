"""Builds the Auto-Align helper (lyrix-align) and checks the result.

Run from the helper folder with Python 3.12 (64-bit):

    py -3.12 build_helper.py --setup      # once: makes .venv and installs the pinned libraries
    py -3.12 build_helper.py              # builds dist\\lyrix-align and runs its self-test
    py -3.12 build_helper.py --models     # also copies the speech + Demucs models into model\\
    py -3.12 build_helper.py --fetch-aligner --no-build   # once: downloads Qwen3-ForcedAligner (~1.8 GB)
    py -3.12 build_helper.py --cpu --setup   # the CPU-only variant: .venv-cpu -> dist-cpu\\lyrix-align
    py -3.12 build_helper.py --cpu           # (smaller, no NVIDIA support; same code)

The output layout is what main.js expects:
    helper\\dist\\lyrix-align\\lyrix-align.exe          (development: npm start)
    helper\\model\\whisper-turbo\\, helper\\model\\demucs\\hub\\checkpoints\\, helper\\model\\qwen3-forced-aligner\\
electron-builder copies both into <resources>\\helper and <resources>\\models for the installed app.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = 'lyrix-align'
IS_WIN = os.name == 'nt'
TORCH_VERSION = '2.14.1'
TORCH_INDEX = {'gpu': 'https://download.pytorch.org/whl/cu126', 'cpu': 'https://download.pytorch.org/whl/cpu'}
# DLLs in PyTorch's CUDA build that nothing the helper runs links to or loads (checked with the
# import tables and traced runs): multi-GPU solver, random numbers, a spare NVRTC, the profiler.
# Keep cudnn_engines_precompiled64_9.dll (490 MB): without it Demucs and Qwen3 quietly fall back to the
# CPU (tested Dec 2026: 7x slower, word times off by up to 0.8 s).
UNUSED_TORCH_DLLS = ('cusolverMg64_11.dll', 'curand64_10.dll', 'nvrtc64_120_0.alt.dll', 'nvperf_host.dll')
VARIANT = 'gpu'  # set by --cpu


def paths():
    """(venv, dist, work) for the variant being set up or built."""
    tail = '' if VARIANT == 'gpu' else '-cpu'
    return tuple(os.path.join(HERE, d + tail) for d in ('.venv', 'dist', 'build'))
ALIGNER_REPO = 'Qwen/Qwen3-ForcedAligner-0.6B'
ALIGNER_DIR = os.path.join(HERE, 'model', 'qwen3-forced-aligner')


def venv_python():
    VENV = paths()[0]
    return os.path.join(VENV, 'Scripts', 'python.exe') if IS_WIN else os.path.join(VENV, 'bin', 'python')


def run(cmd, **kw):
    print('>', ' '.join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


REQUIREMENTS = os.path.join(HERE, 'requirements.txt')


def pinned_names():
    """The package names in requirements.txt (the helper's whole run-time set)."""
    with open(REQUIREMENTS, encoding='utf-8') as f:
        return [l.split('#', 1)[0].strip().split('==')[0] for l in f if l.split('#', 1)[0].strip()]


def setup():
    if sys.version_info[:2] != (3, 12):
        sys.exit(f'Use Python 3.12 (this is {sys.version.split()[0]}). The shipped helper was built with 3.12.')
    if not os.path.exists(venv_python()):
        run([sys.executable, '-m', 'venv', paths()[0]])
    py = venv_python()
    pip = [py, '-m', 'pip', 'install', '--upgrade']
    run(pip + ['pip', 'wheel'])
    torch = f'torch=={TORCH_VERSION}' + ('+cu126' if VARIANT == 'gpu' else '')
    # --no-deps everywhere: requirements.txt is already the complete set, so no package's unused
    # extras (qwen-asr's web demo, librosa's numba, ...) are installed and bundled.
    run(pip + ['--no-deps', '--index-url', TORCH_INDEX[VARIANT], torch])
    run(pip + ['--no-deps', '-r', REQUIREMENTS])
    run(pip + ['-c', REQUIREMENTS, 'pyinstaller'])  # build tool only; the pins keep its deps from moving ours
    print(f"\nSetup done. Now run:  py -3.12 build_helper.py{' --cpu' if VARIANT == 'cpu' else ''}")


def site_packages(py):
    return subprocess.check_output([py, '-c', 'import sysconfig; print(sysconfig.get_paths()["purelib"])'], text=True).strip()


def build():
    py = venv_python()
    if not os.path.exists(py):
        sys.exit('No build environment yet. Run:  py -3.12 build_helper.py --setup')
    _, DIST, WORK = paths()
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
         '--hidden-import', 'qwen_align', '--hidden-import', 'syllables',
         '--collect-data', 'cmudict', '--copy-metadata', 'cmudict',   # the dictionary file it reads at run time
         '--collect-data', 'faster_whisper',            # Silero VAD model shipped inside the package
         '--collect-submodules', 'demucs', '--collect-data', 'demucs',   # remote\\files.txt, *.yaml
         '--collect-binaries', 'ctranslate2',
         '--collect-all', 'av',
         '--collect-all', 'qwen_asr',                    # Qwen3-ForcedAligner code and its data files
         '--collect-submodules', 'transformers',         # transformers imports its parts lazily
         *[a for n in pinned_names() for a in ('--copy-metadata', n)],   # transformers checks its dependencies' versions
         # qwen-asr always imports nagisa (a Japanese word splitter), even for English. Its compiled
         # part (nagisa_utils.pyd) imports six.moves, which PyInstaller cannot see inside a .pyd,
         # and it loads its dictionary from nagisa\\data when imported.
         '--hidden-import', 'six', '--hidden-import', 'six.moves', '--hidden-import', 'gzip',
         '--collect-data', 'nagisa',
         *nagisa_src,
         '--hidden-import', 'logging', '--hidden-import', 'random', '--hidden-import', 'argparse',
         '--hidden-import', 'codecs', '--hidden-import', 'dynet', '--hidden-import', 'dynet_config',
         os.path.join(HERE, 'align.py')])
    torch_lib = os.path.join(out_dir, '_internal', 'torch', 'lib')
    for dll in UNUSED_TORCH_DLLS:
        if os.path.isfile(os.path.join(torch_lib, dll)):
            os.remove(os.path.join(torch_lib, dll))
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
        print(f"Qwen3 aligner check passed on {report.get('device')}: {report.get('words')} | syllables: {report.get('syllables')}")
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--setup', action='store_true', help='create .venv and install the pinned libraries')
    ap.add_argument('--cpu', action='store_true', help='the CPU-only variant (.venv-cpu, dist-cpu)')
    ap.add_argument('--models', action='store_true', help='copy the models from the installed app into model\\')
    ap.add_argument('--app-resources', default=os.path.join(HERE, '..', '..', 'resources'),
                    help='the installed app\'s resources folder (default: ..\\..\\resources)')
    ap.add_argument('--fetch-aligner', action='store_true', help='download the Qwen3 word-aligner model into model\\')
    ap.add_argument('--no-build', action='store_true', help='skip the PyInstaller build')
    args = ap.parse_args()
    global VARIANT
    VARIANT = 'cpu' if args.cpu else 'gpu'
    if args.setup:
        return setup()
    if args.models:
        copy_models(os.path.abspath(args.app_resources))
    if args.fetch_aligner:
        fetch_aligner()
    if not args.no_build:
        selftest(build())


if __name__ == '__main__':
    main()
