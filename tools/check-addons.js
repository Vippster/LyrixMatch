// Test of the AI add-on runtime update (main.js addons-status / addons-install), with a stand-in for
// Electron, a test addons.json and a local web server. An installed runtime from an older addons.json
// (no zip.sha256 stamp) must count as out of date; updating it must download only the helper zip,
// keep the PyTorch DLLs that still match, and leave the models alone. Run: node tools/check-addons.js
const assert = require('assert');
const crypto = require('crypto');
const fs = require('fs');
const http = require('http');
const Module = require('module');
const os = require('os');
const path = require('path');
const { execFileSync } = require('child_process');

const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lyrix-addons-'));
process.env.LOCALAPPDATA = tmp;
const root = path.join(tmp, 'LyrixMatch', 'addons');
const sha = (b) => crypto.createHash('sha256').update(b).digest('hex');
const put = (file, data) => { fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, data); };
const read = (file) => fs.readFileSync(file, 'utf8');
const LIB = 'lyrix-align/_internal/torch/lib';
const EXE = `lyrix-align/lyrix-align${process.platform === 'win32' ? '.exe' : ''}`;

// The new helper zip, served from a local web server. Anything else it is asked for is a 404.
const src = path.join(tmp, 'src');
put(path.join(src, EXE), 'new helper');
const zip = path.join(tmp, 'runtime.zip');
execFileSync(process.platform === 'win32' ? path.join(process.env.SystemRoot, 'System32', 'tar.exe') : 'tar', ['-a', '-cf', zip, '-C', src, 'lyrix-align']);
const zipBytes = fs.readFileSync(zip);
const asked = [];
const server = http.createServer((req, res) => {
  asked.push(req.url);
  if (req.url === '/runtime.zip') { res.writeHead(200, { 'Content-Length': zipBytes.length }); res.end(zipBytes); } else { res.writeHead(404); res.end(); }
});

const handlers = {};
const electron = {
  app: { isPackaged: false, getPath: () => tmp, getVersion: () => '0.0.0', whenReady: () => new Promise(() => {}), on() {}, quit() {},
         requestSingleInstanceLock: () => true, getName: () => 'lyrixmatch-check', setAppUserModelId() {} },
  BrowserWindow: function () {}, dialog: {}, shell: {}, Menu: { buildFromTemplate: () => ({}), setApplicationMenu() {} },
  ipcMain: { handle: (name, fn) => { handlers[name] = fn; }, on() {} },
};
const load = Module._load;
Module._load = function (request) { return request === 'electron' ? electron : load.apply(this, arguments); };
require(path.join(__dirname, '..', 'main.js'));

const progress = [];
const event = { sender: { isDestroyed: () => false, send: (_ch, m) => progress.push(m) } };
const status = async () => (await handlers['addons-status']()).installed;

(async () => {
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const base = `http://127.0.0.1:${server.address().port}`;
  const manifest = {
    version: 'test',
    packs: { line: { title: 'Line timing', parts: ['runtime', 'whisper-turbo', 'demucs'] },
             word: { title: 'Word timing', parts: ['qwen3-forced-aligner'], needs: 'line' } },
    parts: {
      'runtime-cpu': { title: 'AI runtime', dest: 'runtime', variant: 'cpu',
        zip: [{ url: `${base}/runtime.zip`, size: zipBytes.length, sha256: sha(zipBytes) }],
        wheels: [{ url: `${base}/torch.whl`, size: 1, sha256: '0'.repeat(64), from: 'torch/lib/', pattern: '*.dll', to: LIB, skip: [],
                   files: { 'a.dll': sha('torch a'), 'b.dll': sha('torch b') } }] },
      'whisper-turbo': { title: 'Whisper', dest: 'models/whisper-turbo', files: [{ url: `${base}/w`, size: 1, sha256: '0'.repeat(64), path: 'model.bin' }] },
      demucs: { title: 'Demucs', dest: 'models/demucs', files: [] },
      'qwen3-forced-aligner': { title: 'Qwen3', dest: 'models/qwen3-forced-aligner', files: [] },
    },
  };
  put(path.join(tmp, 'addons.json'), JSON.stringify(manifest));
  process.env.LYRIX_ADDONS_JSON = path.join(tmp, 'addons.json');

  // An install from an older addons.json: no zip.sha256, PyTorch DLLs that still match, plus a stale extra one.
  put(path.join(root, 'runtime', 'variant.txt'), 'cpu');
  put(path.join(root, 'runtime', EXE), 'old helper');
  put(path.join(root, 'runtime', LIB, 'a.dll'), 'torch a');
  put(path.join(root, 'runtime', LIB, 'b.dll'), 'torch b');
  put(path.join(root, 'runtime', LIB, 'old-extra.dll'), 'gone');
  const models = { 'models/whisper-turbo/model.bin': 'whisper', 'models/demucs/hub/checkpoints/x.th': Buffer.alloc(6 * 2 ** 20, 1),
                   'models/qwen3-forced-aligner/config.json': '{}' };
  for (const [f, d] of Object.entries(models)) put(path.join(root, f), d);
  const modelIno = Object.keys(models).map((f) => fs.statSync(path.join(root, f)).ino);

  let s = await status();
  assert.ok(s.runtime && s.runtimeVariant === 'cpu' && !s.runtimeCurrent, 'an unstamped runtime counts as out of date');
  assert.ok(s['whisper-turbo'] && s.demucs && s['qwen3-forced-aligner']);

  // Update: only the runtime, only its zip downloaded, DLLs kept, models untouched.
  let r = await handlers['addons-install'](event, ['line', 'word'], 'cpu');
  assert.deepStrictEqual(r, { ok: true, installed: ['runtime-cpu'] }, JSON.stringify(r));
  assert.deepStrictEqual(asked, ['/runtime.zip'], 'only the helper zip is downloaded');
  assert.ok(progress.some((m) => m.stage === 'checking'));
  assert.strictEqual(read(path.join(root, 'runtime', EXE)), 'new helper');
  assert.strictEqual(read(path.join(root, 'runtime', LIB, 'a.dll')), 'torch a');
  assert.strictEqual(read(path.join(root, 'runtime', LIB, 'b.dll')), 'torch b');
  assert.ok(!fs.existsSync(path.join(root, 'runtime', LIB, 'old-extra.dll')), 'only the listed DLLs are carried over');
  assert.strictEqual(read(path.join(root, 'runtime', 'zip.sha256')), sha(zipBytes));
  assert.deepStrictEqual(Object.keys(models).map((f) => fs.statSync(path.join(root, f)).ino), modelIno, 'models are not touched');
  assert.ok(!fs.existsSync(path.join(root, 'runtime.old')) && !fs.existsSync(path.join(root, 'staging', 'runtime-cpu')));
  s = await status();
  assert.ok(s.runtimeCurrent, 'up to date after the update');

  // Up to date: nothing to do.
  asked.length = 0;
  r = await handlers['addons-install'](event, ['line'], 'cpu');
  assert.deepStrictEqual(r, { ok: true, installed: [] });
  assert.deepStrictEqual(asked, []);

  // A DLL that no longer matches: PyTorch's wheel must be downloaded (404 here), and the failed
  // update leaves the installed runtime as it was.
  put(path.join(root, 'runtime', 'zip.sha256'), 'older');
  put(path.join(root, 'runtime', LIB, 'b.dll'), 'damaged');
  asked.length = 0;
  r = await handlers['addons-install'](event, ['line'], 'cpu');
  assert.ok(!r.ok && /torch\.whl/.test(r.error), JSON.stringify(r));
  assert.ok(asked.includes('/torch.whl'));
  assert.strictEqual(read(path.join(root, 'runtime', EXE)), 'new helper');
  assert.strictEqual(read(path.join(root, 'runtime', LIB, 'b.dll')), 'damaged');

  console.log('add-on runtime update OK');
  server.close();
  fs.rmSync(tmp, { recursive: true, force: true });
  process.exit(0);
})().catch((e) => { console.log(`FAIL add-on runtime update: ${e.message}`); process.exit(1); });
