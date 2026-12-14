// Smoke test for main.js: loads it with a stand-in for Electron, checks the IPC handlers register,
// and calls the side-effect-free ones. Catches things like a function deleted by mistake
// (a ReferenceError only shows up when a handler runs). Run: node tools/check-main.js
const Module = require('module');
const os = require('os');
const path = require('path');

const handlers = {};
const electron = {
  app: { isPackaged: false, getPath: () => os.tmpdir(), getVersion: () => require('../package.json').version, whenReady: () => new Promise(() => {}), on() {}, quit() {},
         requestSingleInstanceLock: () => true, getName: () => 'lyrixmatch-check', setAppUserModelId() {} },
  BrowserWindow: function () {}, dialog: {}, shell: {}, Menu: { buildFromTemplate: () => ({}), setApplicationMenu() {} },
  ipcMain: { handle: (name, fn) => { handlers[name] = fn; }, on() {} },
};
const load = Module._load;
Module._load = function (request) { return request === 'electron' ? electron : load.apply(this, arguments); };
require(path.join(__dirname, '..', 'main.js'));

const SAFE = ['app-version', 'auto-align-status', 'get-app-config', 'get-window-settings', 'vocals-cache-info'];
let failed = 0;
(async () => {
  for (const name of ['auto-align-start', 'fill-words-start', 'dictate-start', ...SAFE]) {
    if (!handlers[name]) { console.log(`MISSING handler: ${name}`); failed++; }
  }
  for (const name of SAFE) {
    try { await handlers[name]({}); console.log(`ok   ${name}`); }
    catch (e) { console.log(`FAIL ${name}: ${e.message}`); failed++; }
  }
  console.log(failed ? `${failed} problem(s) in main.js` : `main.js OK (${Object.keys(handlers).length} handlers)`);
  process.exit(failed ? 1 : 0);
})();
