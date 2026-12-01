"""Starts SOFA's infer.py with its audio loading switched to librosa.

Newer torchaudio (2.9+) hands file reading to a separate package, torchcodec, which in turn
needs FFmpeg libraries installed. SOFA only uses torchaudio to read the clips and already falls
back to librosa when torchaudio is missing, so this flips that switch without changing SOFA's
files. Run with the SOFA repository as the working folder; the arguments go to infer.py."""
import os
import runpy
import sys

repo = os.getcwd()
sys.path.insert(0, repo)
try:
    import modules.utils.load_wav as load_wav
    load_wav.installed_torchaudio = False
except ImportError:
    pass  # a SOFA version without this module: let infer.py load audio its own way
sys.argv = [os.path.join(repo, 'infer.py')] + sys.argv[1:]
runpy.run_path(os.path.join(repo, 'infer.py'), run_name='__main__')
