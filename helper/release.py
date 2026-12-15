"""Makes the AI add-on release files and the app's addons.json.

Run from the helper folder after building both runtimes (build_helper.py, build_helper.py --cpu):

    py -3.12 release.py                    # writes ..\\release\\ (files to upload) and ..\\addons.json
    py -3.12 release.py --base-url URL     # for testing: the release files are served from URL instead

What comes from where:
  runtime-cpu, runtime-nvidia   our helper without PyTorch's DLLs, a zip on this version's GitHub release;
                                the DLLs (NVIDIA's CUDA libraries among them) come from PyTorch's own wheel
                                on download.pytorch.org, the same wheel the runtime is built from
  whisper-turbo          Hugging Face, the faster-whisper conversion faster-whisper itself downloads
  qwen3-forced-aligner   Hugging Face, Qwen/Qwen3-ForcedAligner-0.6B
  demucs                 Meta's own download server (the file Demucs itself downloads)
Hugging Face files are pinned to one commit and must match our tested copy in helper/model.
Every file is listed with its size and SHA-256; the app refuses anything that does not match.
"""
import argparse
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile

from build_helper import TORCH_INDEX, TORCH_VERSION, UNUSED_TORCH_DLLS

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.join(HERE, 'model')
OUT = os.path.join(ROOT, 'release')
REPO = 'Vippster/LyrixMatch'
PART_SIZE = 1900 * 2 ** 20  # GitHub allows 2 GiB per release file
QWEN_REPO = 'Qwen/Qwen3-ForcedAligner-0.6B'
WHISPER_REPO = 'dropbox-dash/faster-whisper-large-v3-turbo'  # faster-whisper's own "large-v3-turbo" (was mobiuslabsgmbh/...)
HF_SKIP = {'.gitattributes', 'README.md'}
# Left out of the runtime zip: these come from PyTorch's wheel instead (torch/lib), or are a spare
# cuDNN loader CTranslate2 ships (it finds cuDNN in torch/lib, see align.add_cuda_library_paths).
TORCH_LIB = os.path.join('_internal', 'torch', 'lib')
NOT_IN_ZIP = (TORCH_LIB + os.sep, os.path.join('_internal', 'ctranslate2', 'cudnn64_9.dll'))
DEMUCS = ('https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th',
          'hub/checkpoints/955717e8-8726e21a.th')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def entry(file, url, **extra):
    return {'url': url, 'size': os.path.getsize(file), 'sha256': sha256(file), **extra}


def zip_part(name, src, arc_root, base_url, leave_out=()):
    """Zips src (inside the zip under arc_root, or at its top if arc_root is ''), splits it into
    PART_SIZE pieces and returns their entries. Joined in order, the pieces are the zip."""
    zpath = os.path.join(OUT, name + '.zip')
    print(f'zipping {src} ...', flush=True)
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for folder, _, files in os.walk(src):
            for f in files:
                full = os.path.join(folder, f)
                if os.path.relpath(full, src).startswith(leave_out):
                    continue
                z.write(full, os.path.join(arc_root, os.path.relpath(full, src)))
        if arc_root:  # the runtimes carry NVIDIA's and FFmpeg's binaries: their terms go with them
            z.write(os.path.join(ROOT, 'THIRD_PARTY_NOTICES.md'), os.path.join(arc_root, 'THIRD_PARTY_NOTICES.md'))
    if os.path.getsize(zpath) <= PART_SIZE:
        return [entry(zpath, f'{base_url}/{name}.zip')]
    pieces = []
    with open(zpath, 'rb') as f:
        for i, block in enumerate(iter(lambda: f.read(PART_SIZE), b''), 1):
            piece = f'{zpath}.{i:03d}'
            with open(piece, 'wb') as out:
                out.write(block)
            pieces.append(entry(piece, f'{base_url}/{name}.zip.{i:03d}'))
    os.remove(zpath)
    return pieces


def hf_files(repo, local_dir):
    """Pins the Hugging Face commit and checks our tested copy is byte-for-byte that commit."""
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}') as r:
        commit = json.load(r)['sha']
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/tree/{commit}') as r:
        remote = {f['path']: f for f in json.load(r) if f['type'] == 'file'}
    out = []
    for name in sorted(remote):
        if name in HF_SKIP:
            continue
        e = entry(os.path.join(local_dir, name), f'https://huggingface.co/{repo}/resolve/{commit}/{name}', path=name)
        lfs = remote[name].get('lfs')
        if e['size'] != remote[name]['size'] or (lfs and lfs['oid'] != e['sha256']):
            raise SystemExit(f'{name} differs from {repo}@{commit}: refusing to point users at a different model.')
        out.append(e)
    return out


def torch_wheel(variant, lib_dir):
    """PyTorch's own wheel for this build, from its index page (which carries the SHA-256).
    files: the SHA-256 of each DLL the app takes from it, from our build's torch/lib (pip installs
    the wheel's files unchanged), so an app update can keep a runtime's DLLs that already match."""
    index, tag = TORCH_INDEX[variant], 'cu126' if variant == 'gpu' else 'cpu'
    name = f'torch-{TORCH_VERSION}%2B{tag}-cp312-cp312-win_amd64.whl'
    with urllib.request.urlopen(f'{index}/torch/') as r:
        page = r.read().decode()
    sha = page.split(name + '#sha256=', 1)[1][:64]
    url = f'{index}/{name}'
    with urllib.request.urlopen(urllib.request.Request(url, method='HEAD')) as r:
        size = int(r.headers['Content-Length'])
    return [{'url': url, 'size': size, 'sha256': sha, 'from': 'torch/lib/', 'pattern': '*.dll',
             'to': 'lyrix-align/_internal/torch/lib', 'skip': list(UNUSED_TORCH_DLLS),
             'files': {f: sha256(os.path.join(lib_dir, f)) for f in sorted(os.listdir(lib_dir)) if f.lower().endswith('.dll')}}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base-url', help='where the release files will be served (default: this version on GitHub)')
    a = ap.parse_args()
    version = json.load(open(os.path.join(ROOT, 'package.json'), encoding='utf-8'))['version']
    base = (a.base_url or f'https://github.com/{REPO}/releases/download/v{version}').rstrip('/')
    os.makedirs(OUT, exist_ok=True)
    for old in os.listdir(OUT):  # only our own earlier output: notes and anything else in the folder stay
        if old.startswith('lyrixmatch-') or old == 'addons.json':
            os.remove(os.path.join(OUT, old))
    demucs_local = os.path.join(MODEL, 'demucs', DEMUCS[1])
    manifest = {
        'version': version,
        'packs': {
            'line': {'title': 'Line timing', 'parts': ['runtime', 'whisper-turbo', 'demucs'],
                     'about': 'Times lines, writes lyrics from the singing, isolates vocals.'},
            'word': {'title': 'Word timing', 'parts': ['qwen3-forced-aligner'], 'needs': 'line',
                     'about': 'Times every word and syllable.'},
        },
        'parts': {
            'runtime-cpu': {'title': 'AI runtime (any PC)', 'dest': 'runtime', 'variant': 'cpu',
                            'zip': zip_part('lyrixmatch-ai-runtime-cpu', os.path.join(HERE, 'dist-cpu', 'lyrix-align'), 'lyrix-align', base, NOT_IN_ZIP),
                            'wheels': torch_wheel('cpu', os.path.join(HERE, 'dist-cpu', 'lyrix-align', TORCH_LIB))},
            'runtime-nvidia': {'title': 'AI runtime (NVIDIA graphics card)', 'dest': 'runtime', 'variant': 'nvidia',
                               'zip': zip_part('lyrixmatch-ai-runtime-nvidia', os.path.join(HERE, 'dist', 'lyrix-align'), 'lyrix-align', base, NOT_IN_ZIP),
                               'wheels': torch_wheel('gpu', os.path.join(HERE, 'dist', 'lyrix-align', TORCH_LIB))},
            'whisper-turbo': {'title': 'Whisper large-v3-turbo (speech)', 'dest': 'models/whisper-turbo',
                              'files': hf_files(WHISPER_REPO, os.path.join(MODEL, 'whisper-turbo'))},
            'demucs': {'title': 'Demucs htdemucs (vocals)', 'dest': 'models/demucs',
                       'files': [entry(demucs_local, DEMUCS[0], path=DEMUCS[1])]},
            'qwen3-forced-aligner': {'title': 'Qwen3-ForcedAligner-0.6B (words)', 'dest': 'models/qwen3-forced-aligner',
                                     'files': hf_files(QWEN_REPO, os.path.join(MODEL, 'qwen3-forced-aligner'))},
        },
    }
    with open(os.path.join(ROOT, 'addons.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(manifest, f, indent=1)
        f.write('\n')
    shutil.copy(os.path.join(ROOT, 'addons.json'), OUT)
    # The installer's add-ons page shows these download sizes (build/installer.nsh).
    files_of = lambda part: part.get('zip', []) + part.get('wheels', []) + part.get('files', [])
    size = lambda *keys: sum(f['size'] for k in keys for f in files_of(manifest['parts'][k]))
    gb = lambda b: f'{b / 2**30:.1f} GB'
    with open(os.path.join(ROOT, 'build', 'addon-sizes.nsh'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('; Written by helper/release.py\n'
                f'!define AI_LINE_CPU "{gb(size("runtime-cpu", "whisper-turbo", "demucs"))}"\n'
                f'!define AI_LINE_NVIDIA "{gb(size("runtime-nvidia", "whisper-turbo", "demucs"))}"\n'
                f'!define AI_WORD "{gb(size("qwen3-forced-aligner"))}"\n')
    for key, part in manifest['parts'].items():
        files = files_of(part)
        print(f'{key}: {sum(f["size"] for f in files) / 2**20:.0f} MB in {len(files)} file(s)')
    print(f'\nUpload everything in {OUT} to the v{version} release. addons.json is also written to the app folder.')


if __name__ == '__main__':
    main()
