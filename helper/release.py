"""Makes the AI add-on release files and the app's addons.json.

Run from the helper folder after building both runtimes (build_helper.py, build_helper.py --cpu):

    py -3.12 release.py                    # writes ..\\release\\ (files to upload) and ..\\addons.json
    py -3.12 release.py --base-url URL     # for testing: the release files are served from URL instead

What comes from where:
  runtime-cpu, runtime-nvidia, whisper-turbo   zips on this version's GitHub release (split under 2 GB)
  qwen3-forced-aligner   Hugging Face, Qwen/Qwen3-ForcedAligner-0.6B, pinned to one commit
  demucs                 Meta's own download server (the file Demucs itself downloads)
Whisper is ours to host because no official upload is the exact int8 conversion we tested.
Every file is listed with its size and SHA-256; the app refuses anything that does not match.
"""
import argparse
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.join(HERE, 'model')
OUT = os.path.join(ROOT, 'release')
REPO = 'Vippster/LyrixMatch'
PART_SIZE = 1900 * 2 ** 20  # GitHub allows 2 GiB per release file
QWEN_REPO = 'Qwen/Qwen3-ForcedAligner-0.6B'
QWEN_SKIP = {'.gitattributes', 'README.md'}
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


def zip_part(name, src, arc_root, base_url):
    """Zips src (inside the zip under arc_root, or at its top if arc_root is ''), splits it into
    PART_SIZE pieces and returns their entries. Joined in order, the pieces are the zip."""
    zpath = os.path.join(OUT, name + '.zip')
    print(f'zipping {src} ...', flush=True)
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as z:
        for folder, _, files in os.walk(src):
            for f in files:
                full = os.path.join(folder, f)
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


def qwen_files():
    """Pins the Hugging Face commit and checks our tested copy is byte-for-byte that commit."""
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{QWEN_REPO}') as r:
        commit = json.load(r)['sha']
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{QWEN_REPO}/tree/{commit}') as r:
        remote = {f['path']: f for f in json.load(r) if f['type'] == 'file'}
    out = []
    for name in sorted(remote):
        if name in QWEN_SKIP:
            continue
        local = os.path.join(MODEL, 'qwen3-forced-aligner', name)
        e = entry(local, f'https://huggingface.co/{QWEN_REPO}/resolve/{commit}/{name}', path=name)
        lfs = remote[name].get('lfs')
        if e['size'] != remote[name]['size'] or (lfs and lfs['oid'] != e['sha256']):
            raise SystemExit(f'{name} differs from {QWEN_REPO}@{commit}: refusing to point users at a different model.')
        out.append(e)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base-url', help='where the release files will be served (default: this version on GitHub)')
    a = ap.parse_args()
    version = json.load(open(os.path.join(ROOT, 'package.json'), encoding='utf-8'))['version']
    base = (a.base_url or f'https://github.com/{REPO}/releases/download/v{version}').rstrip('/')
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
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
                            'zip': zip_part('lyrixmatch-ai-runtime-cpu', os.path.join(HERE, 'dist-cpu', 'lyrix-align'), 'lyrix-align', base)},
            'runtime-nvidia': {'title': 'AI runtime (NVIDIA graphics card)', 'dest': 'runtime', 'variant': 'nvidia',
                               'zip': zip_part('lyrixmatch-ai-runtime-nvidia', os.path.join(HERE, 'dist', 'lyrix-align'), 'lyrix-align', base)},
            'whisper-turbo': {'title': 'Whisper large-v3-turbo (speech)', 'dest': 'models/whisper-turbo',
                              'zip': zip_part('lyrixmatch-model-whisper-turbo', os.path.join(MODEL, 'whisper-turbo'), '', base)},
            'demucs': {'title': 'Demucs htdemucs (vocals)', 'dest': 'models/demucs',
                       'files': [entry(demucs_local, DEMUCS[0], path=DEMUCS[1])]},
            'qwen3-forced-aligner': {'title': 'Qwen3-ForcedAligner-0.6B (words)', 'dest': 'models/qwen3-forced-aligner',
                                     'files': qwen_files()},
        },
    }
    with open(os.path.join(ROOT, 'addons.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(manifest, f, indent=1)
        f.write('\n')
    shutil.copy(os.path.join(ROOT, 'addons.json'), OUT)
    # The installer's add-ons page shows these download sizes (build/installer.nsh).
    size = lambda *keys: sum(f['size'] for k in keys for f in manifest['parts'][k].get('zip', []) + manifest['parts'][k].get('files', []))
    gb = lambda b: f'{b / 2**30:.1f} GB'
    with open(os.path.join(ROOT, 'build', 'addon-sizes.nsh'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('; Written by helper/release.py\n'
                f'!define AI_LINE_CPU "{gb(size("runtime-cpu", "whisper-turbo", "demucs"))}"\n'
                f'!define AI_LINE_NVIDIA "{gb(size("runtime-nvidia", "whisper-turbo", "demucs"))}"\n'
                f'!define AI_WORD "{gb(size("qwen3-forced-aligner"))}"\n')
    for key, part in manifest['parts'].items():
        files = part.get('zip', []) + part.get('files', [])
        print(f'{key}: {sum(f["size"] for f in files) / 2**20:.0f} MB in {len(files)} file(s)')
    print(f'\nUpload everything in {OUT} to the v{version} release. addons.json is also written to the app folder.')


if __name__ == '__main__':
    main()
