const { app, BrowserWindow, ipcMain, dialog, Menu, shell } = require('electron');
const path = require('path');
const fs = require('fs/promises');
const fsSync = require('fs');

const AUDIO_EXTENSIONS = new Set([
  '.mp3', '.wav', '.flac', '.aac', '.ogg', '.opus', '.m4a',
  '.wma', '.aiff', '.aif', '.webm', '.mp4', '.mpeg',
]);

function isAudioExt(name) {
  return AUDIO_EXTENSIONS.has(path.extname(name).toLowerCase());
}

// ── Window settings ──────────────────────────────────────────────────────
// Kept in a small JSON file (not the renderer's localStorage) specifically
// so main.js can read them synchronously *before* the window is even
// created — things like "always full screen" and "remember window size"
// have to be applied at BrowserWindow construction time, which happens
// before the renderer (and its localStorage-backed settings) exists at all.
const windowSettingsPath = path.join(app.getPath('userData'), 'window-settings.json');
const DEFAULT_WINDOW_SETTINGS = {
  alwaysFullScreen: false,
  rememberWindowBounds: true,
  alwaysOnTop: false,
  lastBounds: null, // { width, height, x, y } — only used when rememberWindowBounds is on
};
function loadWindowSettings() {
  try {
    const raw = fsSync.readFileSync(windowSettingsPath, 'utf8');
    return { ...DEFAULT_WINDOW_SETTINGS, ...JSON.parse(raw) };
  } catch (e) {
    return { ...DEFAULT_WINDOW_SETTINGS };
  }
}
function saveWindowSettings(ws) {
  try { fsSync.writeFileSync(windowSettingsPath, JSON.stringify(ws)); }
  catch (e) { console.warn('[main] window settings save failed:', e.message); }
}
let windowSettings = loadWindowSettings();

// ── App config: projects folder, first-run, recents, last import path ────
// Kept in the main process (not renderer localStorage) since the menu's
// "Recent Projects" submenu and default dialog locations both need it
// before the renderer has necessarily loaded or responded.
const appConfigPath = path.join(app.getPath('userData'), 'app-config.json');
const DEFAULT_PROJECTS_FOLDER = path.join(app.getPath('documents'), 'LyrixMatch Projects');
const DEFAULT_APP_CONFIG = {
  hasCompletedFirstRunSetup: false,
  projectsFolderPath: DEFAULT_PROJECTS_FOLDER,
  recentProjects: [], // { name, path, lastOpened }
  lastImportPath: null, // remembered folder for the file/folder import pickers
};
function loadAppConfig() {
  try {
    const raw = fsSync.readFileSync(appConfigPath, 'utf8');
    return { ...DEFAULT_APP_CONFIG, ...JSON.parse(raw) };
  } catch (e) {
    return { ...DEFAULT_APP_CONFIG };
  }
}
function saveAppConfig(cfg) {
  try { fsSync.writeFileSync(appConfigPath, JSON.stringify(cfg, null, 2)); }
  catch (e) { console.warn('[main] app config save failed:', e.message); }
}
let appConfig = loadAppConfig();

// Recent Projects only ever grows via addRecentProject() — if the user
// deletes a project file directly in Explorer/Finder, the menu would keep
// showing a "ghost" entry pointing at nothing. Prune anything that's no
// longer actually on disk before the list is ever shown.
function pruneRecentProjects() {
  const before = appConfig.recentProjects.length;
  appConfig.recentProjects = appConfig.recentProjects.filter(p => {
    try { return fsSync.existsSync(p.path); } catch (e) { return false; }
  });
  if (appConfig.recentProjects.length !== before) saveAppConfig(appConfig);
}
pruneRecentProjects();

function addRecentProject(name, filePath) {
  appConfig.recentProjects = appConfig.recentProjects.filter(p => p.path !== filePath);
  appConfig.recentProjects.unshift({ name, path: filePath, lastOpened: Date.now() });
  appConfig.recentProjects = appConfig.recentProjects.slice(0, 8);
  saveAppConfig(appConfig);
  buildMenu(); // refresh the Recent Projects submenu with the new entry
}

function buildMenu() {
  pruneRecentProjects(); // catch anything deleted outside the app since the last prune
  const isMac = process.platform === 'darwin';
  const template = [
    ...(isMac ? [{
      label: app.name,
      submenu: [
        { role: 'about' },
        { type: 'separator' },
        { role: 'services' },
        { type: 'separator' },
        { role: 'hide' },
        { role: 'hideOthers' },
        { role: 'unhide' },
        { type: 'separator' },
        { role: 'quit' },
      ],
    }] : []),
    {
      label: 'File',
      submenu: [
        {
          label: 'Save Project',
          accelerator: 'CmdOrCtrl+S',
          click: () => mainWindow && mainWindow.webContents.send('menu:save-project'),
        },
        {
          label: 'Save Project As…',
          accelerator: 'CmdOrCtrl+Shift+S',
          click: () => mainWindow && mainWindow.webContents.send('menu:save-project-as'),
        },
        {
          label: 'Open Project…',
          accelerator: 'CmdOrCtrl+O',
          click: () => mainWindow && mainWindow.webContents.send('menu:open-project'),
        },
        {
          label: 'Recent Projects',
          submenu: appConfig.recentProjects.length
            ? appConfig.recentProjects.map(p => ({
                label: p.name,
                click: () => mainWindow && mainWindow.webContents.send('menu:open-recent-project', p.path),
              }))
            : [{ label: 'No recent projects', enabled: false }],
        },
        { type: 'separator' },
        {
          label: 'Settings…',
          click: () => mainWindow && mainWindow.webContents.send('menu:open-settings'),
        },
        {
          label: 'Clear Cache…',
          click: () => mainWindow && mainWindow.webContents.send('menu:clear-cache'),
        },
        { type: 'separator' },
        isMac ? { role: 'close' } : { role: 'quit' },
      ],
    },
    {
      label: 'Edit',
      submenu: [
        { role: 'undo' },
        { role: 'redo' },
        { type: 'separator' },
        { role: 'cut' },
        { role: 'copy' },
        { role: 'paste' },
        { role: 'selectAll' },
        { type: 'separator' },
        {
          label: 'Keybinds…',
          click: () => mainWindow && mainWindow.webContents.send('menu:open-keybinds'),
        },
      ],
    },
    {
      label: 'View',
      submenu: [
        { role: 'reload' },
        { role: 'forceReload' },
        { role: 'toggleDevTools' },
        { label: 'Show Helper Log', click: () => { try { shell.showItemInFolder(helperLogPath()); } catch (_) { /* nothing to show yet */ } } },
        { type: 'separator' },
        { role: 'resetZoom' },
        { role: 'zoomIn' },
        { role: 'zoomOut' },
        { type: 'separator' },
        { role: 'togglefullscreen' },
      ],
    },
    {
      label: 'Window',
      submenu: [
        { role: 'minimize' },
        { role: 'zoom' },
        ...(isMac ? [{ type: 'separator' }, { role: 'front' }] : [{ role: 'close' }]),
      ],
    },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

// Gives the app its own identity in the Windows taskbar and Start menu (so pinned shortcuts group with the running window).
if (process.platform === 'win32') app.setAppUserModelId('com.lyrixmatch.desktop');

let mainWindow;

function createWindow() {
  const bounds = (windowSettings.rememberWindowBounds && windowSettings.lastBounds)
    ? windowSettings.lastBounds
    : { width: 1440, height: 900 };

  // .ico works as the BrowserWindow/taskbar icon on Windows (and is the same
  // file electron-builder's "build.win.icon" config uses for the packaged
  // .exe) — put your icon at build/icon.ico. If it's missing, Electron just
  // falls back to its default icon rather than failing to launch.
  // Packaged builds carry the icon as an extra resource (build/ is not inside the app archive).
  const iconPath = app.isPackaged ? path.join(process.resourcesPath, 'icon.ico') : path.join(__dirname, 'build', 'icon.ico');

  mainWindow = new BrowserWindow({
    ...bounds,
    backgroundColor: '#050507',
    icon: fsSync.existsSync(iconPath) ? iconPath : undefined,
    fullscreen: !!windowSettings.alwaysFullScreen,
    alwaysOnTop: !!windowSettings.alwaysOnTop,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  mainWindow.loadFile(path.join(__dirname, 'renderer', 'index.html'));

  // Persist size/position as the window is moved/resized, so next launch
  // can restore it — only while "remember window size & position" is on,
  // and skipped while full-screen (that's not a meaningful "bounds" to save).
  const persistBounds = () => {
    if (!windowSettings.rememberWindowBounds || mainWindow.isFullScreen()) return;
    windowSettings.lastBounds = mainWindow.getBounds();
    saveWindowSettings(windowSettings);
  };
  mainWindow.on('resize', persistBounds);
  mainWindow.on('move', persistBounds);

  mainWindow.on('close', (e) => {
    if (forceClose) return;
    if (warnBeforeCloseEnabled && hasUnsavedState) {
      e.preventDefault();
      const choice = dialog.showMessageBoxSync(mainWindow, {
        type: 'warning',
        buttons: ['Cancel', 'Quit Anyway'],
        defaultId: 0,
        cancelId: 0,
        message: "You have tracks with timestamps that haven't been fully embedded yet.",
        detail: 'Sync progress for the current track is saved locally either way, but embedding into the audio files themselves has not happened for everything. Quit anyway?',
      });
      if (choice === 1) {
        forceClose = true;
        mainWindow.close();
      }
    }
  });
}

app.whenReady().then(() => {
  buildMenu();
  createWindow();
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') app.quit();
});

// ── File pickers ────────────────────────────────────────────────────────

ipcMain.handle('pick-audio-files', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    defaultPath: appConfig.lastImportPath || undefined,
    properties: ['openFile', 'multiSelections'],
    filters: [
      { name: 'Audio files', extensions: [...AUDIO_EXTENSIONS].map(e => e.slice(1)) },
      { name: 'All files', extensions: ['*'] },
    ],
  });
  if (result.canceled) return [];
  if (result.filePaths.length) {
    appConfig.lastImportPath = path.dirname(result.filePaths[0]);
    saveAppConfig(appConfig);
  }
  return result.filePaths;
});

ipcMain.handle('pick-folder', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    defaultPath: appConfig.lastImportPath || undefined,
    properties: ['openDirectory'],
  });
  if (result.canceled || !result.filePaths.length) return null;
  appConfig.lastImportPath = result.filePaths[0];
  saveAppConfig(appConfig);
  return result.filePaths[0];
});

// Recursively lists every audio file under a folder. No permission model to
// navigate here at all — this is just a normal filesystem read from a
// trusted, unsandboxed Node process.
ipcMain.handle('list-audio-files-recursive', async (event, folderPath) => {
  const found = [];
  async function walk(dir) {
    let entries;
    try {
      entries = await fs.readdir(dir, { withFileTypes: true });
    } catch (err) {
      console.warn(`[main] couldn't read directory "${dir}":`, err.message);
      return;
    }
    for (const entry of entries) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        await walk(full);
      } else if (entry.isFile() && isAudioExt(entry.name)) {
        found.push(full);
      }
    }
  }
  await walk(folderPath);
  return found;
});

// ── File read/write ─────────────────────────────────────────────────────

ipcMain.handle('read-file', async (event, filePath) => {
  // Returns a Buffer, which Electron's structured-clone hands to the
  // renderer as a Uint8Array — no permission handshake involved.
  return fs.readFile(filePath);
});

// Atomic write: data goes to a temp file beside the target, is flushed to
// disk, then renamed over the original. A crash or full disk mid-write leaves
// the original untouched instead of a half-written audio file. With
// opts.backup, the original is first copied to "<name>.lxbak" (once — an
// existing backup is never overwritten, so it always holds the pristine file).
ipcMain.handle('write-file', async (event, filePath, arrayBuffer, opts = {}) => {
  const tmpPath = `${filePath}.lxtmp-${process.pid}-${Date.now()}`;
  try {
    if (opts && opts.backup) {
      const bakPath = `${filePath}.lxbak`;
      try { await fs.access(bakPath); }
      catch { try { await fs.copyFile(filePath, bakPath); } catch (e) { if (e.code !== 'ENOENT') throw e; } }
    }
    const fh = await fs.open(tmpPath, 'w');
    try {
      await fh.writeFile(Buffer.from(arrayBuffer));
      await fh.sync();
    } finally {
      await fh.close();
    }
    try {
      const st = await fs.stat(filePath);
      await fs.chmod(tmpPath, st.mode);
    } catch { /* target may not exist yet */ }
    try {
      await withRetry(() => fs.rename(tmpPath, filePath));
    } catch (renameErr) {
      // Something (usually antivirus) is holding the file. Fall back to a
      // straight overwrite from the verified temp copy so the save still works.
      if (!['EPERM', 'EBUSY', 'EACCES'].includes(renameErr.code)) throw renameErr;
      await withRetry(() => fs.copyFile(tmpPath, filePath));
      await fs.unlink(tmpPath).catch(() => {});
    }
    return { ok: true };
  } catch (err) {
    try { await fs.unlink(tmpPath); } catch { /* nothing to clean up */ }
    return { ok: false, error: err.message };
  }
});

ipcMain.handle('save-file-as', async (event, suggestedName, arrayBuffer) => {
  const result = await dialog.showSaveDialog(mainWindow, {
    defaultPath: suggestedName,
  });
  if (result.canceled || !result.filePath) return { ok: false, canceled: true };
  try {
    await fs.writeFile(result.filePath, Buffer.from(arrayBuffer));
    return { ok: true, path: result.filePath };
  } catch (err) {
    return { ok: false, error: err.message };
  }
});

// ── App config (Settings > Projects folder, first-run setup) ─────────────
ipcMain.handle('get-app-config', () => appConfig);
ipcMain.handle('set-app-config', (event, partial) => {
  appConfig = { ...appConfig, ...partial };
  saveAppConfig(appConfig);
  return appConfig;
});
ipcMain.handle('pick-projects-folder', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    properties: ['openDirectory', 'createDirectory'],
    defaultPath: appConfig.projectsFolderPath,
  });
  if (result.canceled || !result.filePaths.length) return null;
  return result.filePaths[0];
});
ipcMain.handle('ensure-projects-folder', async (event, folderPath) => {
  try { await fs.mkdir(folderPath || appConfig.projectsFolderPath, { recursive: true }); return true; }
  catch (e) { return false; }
});

// ── Project save/open ──────────────────────────────────────────────────
// "Save Project" always writes back to whatever file is currently open —
// the renderer tracks that path and only calls save-project-to-path once
// one exists. The very first save (or an explicit "Save As") goes through
// save-project-as, which is the only place a new file gets created.
//
// Project files use a dedicated .lxp extension (still plain JSON inside —
// same idea as .docx or .ipynb, where the extension doesn't need to match
// the underlying format) so they're recognizable as this app's own file
// type rather than a generic .json. Opening still accepts .json too, for
// any project saved before this change.
ipcMain.handle('save-project-as', async (event, suggestedName, jsonString) => {
  const result = await dialog.showSaveDialog(mainWindow, {
    defaultPath: path.join(appConfig.projectsFolderPath, suggestedName + '.lxp'),
    filters: [{ name: 'LyrixMatch Project', extensions: ['lxp'] }],
  });
  if (result.canceled || !result.filePath) return { ok: false, canceled: true };
  try {
    await fs.writeFile(result.filePath, jsonString);
    addRecentProject(path.basename(result.filePath, path.extname(result.filePath)), result.filePath);
    return { ok: true, path: result.filePath };
  } catch (err) {
    return { ok: false, error: err.message };
  }
});
ipcMain.handle('save-project-to-path', async (event, filePath, jsonString) => {
  try {
    await fs.writeFile(filePath, jsonString);
    addRecentProject(path.basename(filePath, path.extname(filePath)), filePath);
    return { ok: true, path: filePath };
  } catch (err) {
    return { ok: false, error: err.message };
  }
});
ipcMain.handle('open-project-dialog', async () => {
  const result = await dialog.showOpenDialog(mainWindow, {
    defaultPath: appConfig.projectsFolderPath,
    properties: ['openFile'],
    filters: [{ name: 'LyrixMatch Project', extensions: ['lxp', 'json'] }],
  });
  if (result.canceled || !result.filePaths.length) return null;
  return result.filePaths[0];
});
ipcMain.handle('read-project-file', async (event, filePath) => {
  try {
    const raw = await fs.readFile(filePath, 'utf8');
    addRecentProject(path.basename(filePath, path.extname(filePath)), filePath);
    return { ok: true, data: raw };
  } catch (err) {
    return { ok: false, error: err.message };
  }
});

// ── Cryptographic proof-of-work (lrclib publish gate) ───────────────────
// Node's built-in `crypto` module hashes synchronously with no per-call
// overhead, unlike the browser's crypto.subtle (which is async and meant for
// occasional larger operations, not hundreds of thousands of tiny hashes in
// a tight loop). Solving lrclib's puzzle here instead of in the renderer is
// what turns "Solving puzzle..." from potentially minutes into a fraction of
// a second. Capped at 50M attempts as a safety net against a malformed
// target ever spinning forever.
const crypto = require('crypto');

ipcMain.handle('solve-pow', async (event, prefix, targetHex) => {
  const target = Buffer.from(targetHex, 'hex');
  const MAX_ATTEMPTS = 50_000_000;
  for (let nonce = 0; nonce < MAX_ATTEMPTS; nonce++) {
    const hash = crypto.createHash('sha256').update(prefix + nonce).digest();
    if (Buffer.compare(hash, target) < 0) return nonce;
  }
  return null; // couldn't solve it — let the renderer surface an error
});

// ── Network passthrough ─────────────────────────────────────────────────
// Runs entirely in the main process (plain Node networking), so none of the
// browser's CORS / Private Network Access restrictions apply. This is what
// lets lrcmux and lrclib calls skip the old local proxy and CORS-relay
// fallbacks entirely.

ipcMain.handle('network-fetch', async (event, url, options, timeoutMs) => {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs || 15000);
    try {
      const res = await fetch(url, { ...(options || {}), signal: controller.signal });
      const bodyText = await res.text();
      return { ok: res.ok, status: res.status, statusText: res.statusText, bodyText };
    } finally {
      clearTimeout(timer);
    }
  } catch (err) {
    return { ok: false, status: 0, statusText: err.message, bodyText: '' };
  }
});

// ── "Warn before quitting with unsaved work" (Settings) ──────────────────
// The renderer pushes its current state here since only the main process can
// intercept the window's close event.
let warnBeforeCloseEnabled = false;
let hasUnsavedState = false;
let forceClose = false;

ipcMain.on('set-warn-before-close', (event, enabled) => { warnBeforeCloseEnabled = !!enabled; });
ipcMain.on('report-unsaved-state', (event, unsaved) => { hasUnsavedState = !!unsaved; });

// ── Window settings (Settings > Window) ──────────────────────────────────
ipcMain.handle('get-window-settings', () => windowSettings);
ipcMain.handle('set-window-settings', (event, partial) => {
  windowSettings = { ...windowSettings, ...partial };
  saveWindowSettings(windowSettings);
  if (mainWindow) {
    mainWindow.setFullScreen(!!windowSettings.alwaysFullScreen);
    mainWindow.setAlwaysOnTop(!!windowSettings.alwaysOnTop);
  }
  return windowSettings;
});

// ── Auto-align (built-in: Demucs vocal isolation + Whisper large-v3-turbo + lyric matcher) ──
// Everything the feature needs ships inside the app. There is deliberately no
// model downloading and no engine choice:
//   <resources>/helper/lyrix-align/lyrix-align[.exe]   the Python helper (PyInstaller onedir)
//   <resources>/models/whisper-turbo/                  Whisper large-v3-turbo (faster-whisper format): timing, matching and dictation
//   <resources>/models/demucs/hub/checkpoints/*.th     Demucs htdemucs weights
// In development (npm start) the same layout is read from helper/dist and helper/model,
// and the helper falls back to running helper/align.py with the system Python.
const { spawn } = require('child_process');
const os = require('os');

let alignChild = null;
let alignCancelled = false;

const isWin = process.platform === 'win32';
const modelsRoot = () => (app.isPackaged ? path.join(process.resourcesPath, 'models') : path.join(__dirname, 'helper', 'model'));
const turboDir = () => path.join(modelsRoot(), 'whisper-turbo');
const whisperDir = turboDir; // one speech model for everything: timing, matching and dictation
const demucsHome = () => path.join(modelsRoot(), 'demucs');
const qwenAlignerDir = () => path.join(modelsRoot(), 'qwen3-forced-aligner'); // Qwen3-ForcedAligner-0.6B: word timings

function resolveAlignHelper() {
  const exe = isWin ? 'lyrix-align.exe' : 'lyrix-align';
  const roots = app.isPackaged
    ? [path.join(process.resourcesPath, 'helper')]
    : [path.join(__dirname, 'helper', 'dist')];
  for (const root of roots) {
    const candidate = path.join(root, 'lyrix-align', exe); // onedir layout: starts instantly, unlike one-file
    if (fsSync.existsSync(candidate)) return { command: candidate, args: [] };
  }
  const script = path.join(__dirname, 'helper', 'align.py');
  if (!app.isPackaged && fsSync.existsSync(script)) return { command: isWin ? 'python' : 'python3', args: [script] };
  return null;
}

const helperEnv = () => ({ ...process.env, TORCH_HOME: demucsHome(), PYTHONIOENCODING: 'utf-8' });

// ── Remembered vocals ───────────────────────────────────────────────────
// The helper keeps each song's isolated vocals (16 kHz mono wav, ~8 MB) here, so a second
// Auto-Align, Dictate or Re-align on the same song skips the slow separation step. index.json maps
// the audio file's path to its vocals file, so the player can offer "listen to vocals only".
const vocalCacheDir = () => path.join(app.getPath('userData'), 'vocal-cache');
const vocalIndexPath = () => path.join(vocalCacheDir(), 'index.json');
function readVocalIndex() {
  try { return JSON.parse(fsSync.readFileSync(vocalIndexPath(), 'utf8')) || {}; } catch { return {}; }
}
function rememberVocals(audioPath, vocalsPath) {
  if (!audioPath || !vocalsPath) return;
  try {
    fsSync.mkdirSync(vocalCacheDir(), { recursive: true });
    const idx = readVocalIndex();
    idx[audioPath] = vocalsPath;
    fsSync.writeFileSync(vocalIndexPath(), JSON.stringify(idx));
  } catch { /* the cache is a convenience, never a reason to fail */ }
}
function helperCommonArgs(options = {}) {
  const a = [];
  if (options.useCache !== false) a.push('--cache-dir', vocalCacheDir());
  if (options.useGpu === false) a.push('--device', 'cpu');
  if (options.snapOnsets !== false) a.push('--snap-onsets');
  return a;
}
function vocalCacheInfo() {
  let count = 0, bytes = 0;
  try {
    for (const f of fsSync.readdirSync(vocalCacheDir())) {
      if (!f.endsWith('.wav')) continue;
      count++; bytes += fsSync.statSync(path.join(vocalCacheDir(), f)).size;
    }
  } catch { /* no cache folder yet */ }
  return { count, bytes, dir: vocalCacheDir() };
}

function turboInstalled() { return fsSync.existsSync(path.join(turboDir(), 'model.bin')); }
function qwenAlignerInstalled() { return fsSync.existsSync(path.join(qwenAlignerDir(), 'config.json')); }

// EXPERIMENT: SOFA syllable/sound timing. Development only: it runs from its own Python
// environment (helper/sofa/.venv, made by `build_helper.py --setup-sofa`), not from the bundle.
const sofaDir = () => path.join(__dirname, 'helper', 'sofa');
const sofaPython = () => path.join(sofaDir(), '.venv', isWin ? 'Scripts' : 'bin', isWin ? 'python.exe' : 'python');
function sofaInstalled() {
  if (app.isPackaged) return false;
  try {
    return fsSync.existsSync(sofaPython()) && fsSync.existsSync(path.join(sofaDir(), 'SOFA', 'infer.py'))
      && fsSync.readdirSync(path.join(sofaDir(), 'model')).some((f) => f.endsWith('.ckpt'));
  } catch { return false; }
}
function whisperInstalled() { return fsSync.existsSync(path.join(whisperDir(), 'model.bin')); }
function demucsWeightsInstalled() {
  const dir = path.join(demucsHome(), 'hub', 'checkpoints');
  try {
    return fsSync.readdirSync(dir).some((f) => f.endsWith('.th') && fsSync.statSync(path.join(dir, f)).size > 5 * 1024 * 1024);
  } catch { return false; }
}

// Windows antivirus / indexers often hold a file open for a moment after it is
// written, making rename/remove fail with EPERM/EBUSY/EACCES. Retry briefly.
async function withRetry(fn, attempts = 8) {
  let lastErr;
  for (let i = 0; i < attempts; i++) {
    try { return await fn(); }
    catch (err) {
      lastErr = err;
      if (!['EPERM', 'EBUSY', 'EACCES', 'ENOTEMPTY'].includes(err.code)) throw err;
      await new Promise((r) => setTimeout(r, 250 * (i + 1)));
    }
  }
  throw lastErr;
}

// What is missing, in words a person can act on.
ipcMain.handle('auto-align-status', () => {
  const helper = !!resolveAlignHelper();
  const whisper = whisperInstalled();
  const demucs = demucsWeightsInstalled();
  const missing = [];
  if (!helper) missing.push('the Auto-Align helper');
  if (!whisper) missing.push('the Whisper speech model');
  if (!demucs) missing.push('the Demucs vocal model');
  const dictation = turboInstalled();
  const dictationMissing = [];
  if (!helper) dictationMissing.push('the Auto-Align helper');
  if (!dictation) dictationMissing.push('the Whisper large-v3-turbo dictation model');
  if (!demucs) dictationMissing.push('the Demucs vocal model');
  return { ready: helper && whisper && demucs, helper, whisper, demucs, missing, dictation, dictationReady: helper && dictation && demucs, dictationMissing, qwenAligner: qwenAlignerInstalled(), sofa: sofaInstalled() };
});

ipcMain.handle('auto-align-cancel', () => {
  if (alignChild) { alignCancelled = true; alignChild.kill(); }
  return true;
});

// Spawns the helper with `args`, streams its progress to the renderer, and resolves with
// { ok, result } or { ok:false, code, error }. One job at a time, app-wide.
const helperLogPath = () => path.join(app.getPath('userData'), 'helper.log');
function helperLog(text, fresh) {
  try { (fresh ? fsSync.writeFileSync : fsSync.appendFileSync)(helperLogPath(), text); } catch { /* logging must never break a job */ }
}
function runHelperJob(event, args, cleanup, helperOverride) {
  alignCancelled = false;
  helperLog(`${new Date().toISOString()} job: ${args.join(' ').slice(0, 300)}\n`, true);
  return new Promise((resolve) => {
    let result = null, errorMsg = null, errorCode = null, stderr = '', buffer = '';
    const done = (payload) => { alignChild = null; if (cleanup) cleanup(); resolve(payload); };
    const helper = helperOverride || resolveAlignHelper();
    try {
      alignChild = spawn(helper.command, [...helper.args, '--parent-pid', String(process.pid), ...args], { windowsHide: true, env: helperEnv() });
    } catch (err) {
      return done({ ok: false, code: 'failed', error: err.message });
    }
    const handleLine = (line) => {
      if (!line.trim()) return;
      helperLog(`  > ${line.slice(0, 300)}\n`);
      let msg; try { msg = JSON.parse(line); } catch { return; }
      if (msg.type === 'progress' && !event.sender.isDestroyed()) event.sender.send('auto-align-progress', msg);
      else if (msg.type === 'result') result = msg;
      else if (msg.type === 'error') { errorMsg = msg.message; errorCode = msg.code; }
    };
    alignChild.stdout.setEncoding('utf8');
    alignChild.stdout.on('data', (chunk) => {
      buffer += chunk;
      let nl;
      while ((nl = buffer.indexOf('\n')) >= 0) { handleLine(buffer.slice(0, nl)); buffer = buffer.slice(nl + 1); }
    });
    alignChild.stderr.on('data', (d) => { stderr = (stderr + d.toString()).slice(-2000); helperLog(d.toString()); });
    alignChild.on('error', (err) => done({ ok: false, code: 'failed', error: `Could not start the helper: ${err.message}` }));
    alignChild.on('close', (code) => {
      helperLog(`helper exited with code ${code}\n`);
      if (buffer.trim()) handleLine(buffer);
      if (alignCancelled) return done({ ok: false, code: 'cancelled', error: 'Cancelled.' });
      if (result) return done({ ok: true, result });
      done({ ok: false, code: errorCode || 'failed', error: errorMsg || `Helper exited with code ${code}. ${stderr.trim()}` });
    });
  });
}

ipcMain.handle('auto-align-start', async (event, audioPath, lyricLines, options = {}) => {
  if (alignChild) return { ok: false, code: 'busy', error: 'An alignment is already running.' };
  const helper = resolveAlignHelper();
  if (!helper) return { ok: false, code: 'helper_missing', error: 'The Auto-Align helper is not included in this build.' };
  if (!whisperInstalled() || !demucsWeightsInstalled()) return { ok: false, code: 'model_missing', error: 'The built-in speech or vocal models are missing from this build.' };
  if (typeof audioPath !== 'string' || !audioPath) return { ok: false, code: 'no_audio', error: 'This track has no audio file on disk.' };

  const lyricsTmp = path.join(os.tmpdir(), `lyrix-align-${process.pid}-${Date.now()}.txt`);
  await fs.writeFile(lyricsTmp, (lyricLines || []).join('\n'), 'utf8');
  const args = ['--audio', audioPath, '--lyrics', lyricsTmp, '--model-dir', whisperDir(), '--separate', ...helperCommonArgs(options)];
  if (options.language) args.push('--language', String(options.language));
  // Re-align one line: only listen to the stretch of the song around it.
  if (Number.isFinite(options.windowStart)) args.push('--window-start', String(Math.max(0, options.windowStart)));
  if (Number.isFinite(options.windowEnd)) args.push('--window-end', String(options.windowEnd));

  const res = await runHelperJob(event, args, () => fs.unlink(lyricsTmp).catch(() => {}));
  if (!res.ok) return res;
  const r = res.result;
  rememberVocals(audioPath, r.vocals);
  return { ok: true, lines: r.lines, language: r.language, wordsHeard: r.wordsHeard, heardPreview: r.heardPreview || '', device: r.device || null, vocals: r.vocals || null };
});

// Dictation: Demucs isolates the vocals, Whisper large-v3-turbo writes the lyrics, and its own
// word times become the line times.
ipcMain.handle('dictate-start', async (event, audioPath, options = {}) => {
  if (alignChild) return { ok: false, code: 'busy', error: 'Another Auto-Align job is already running.' };
  const helper = resolveAlignHelper();
  if (!helper) return { ok: false, code: 'helper_missing', error: 'The Auto-Align helper is not included in this build.' };
  if (!turboInstalled() || !demucsWeightsInstalled()) return { ok: false, code: 'model_missing', error: 'The built-in dictation or vocal models are missing from this build.' };
  if (typeof audioPath !== 'string' || !audioPath) return { ok: false, code: 'no_audio', error: 'This track has no audio file on disk.' };
  const args = ['--dictate', '--audio', audioPath, '--model-dir', turboDir(), '--separate', ...helperCommonArgs(options)];
  if (options.language) args.push('--language', String(options.language));
  const res = await runHelperJob(event, args);
  if (!res.ok) return res;
  const r = res.result;
  rememberVocals(audioPath, r.vocals);
  return { ok: true, lines: r.lines || [], language: r.language, wordsHeard: r.wordsHeard, device: r.device || null, vocals: r.vocals || null };
});

// Add word times to lines that are already timed. The line times are sent to the helper and
// come back unchanged; each line's words are matched only within its own slot of the song.
ipcMain.handle('fill-words-start', async (event, audioPath, timedLines, options = {}) => {
  if (alignChild) return { ok: false, code: 'busy', error: 'Another Auto-Align job is already running.' };
  const helper = resolveAlignHelper();
  if (!helper) return { ok: false, code: 'helper_missing', error: 'The Auto-Align helper is not included in this build.' };
  if (!whisperInstalled() || !demucsWeightsInstalled()) return { ok: false, code: 'model_missing', error: 'The built-in speech or vocal models are missing from this build.' };
  if (typeof audioPath !== 'string' || !audioPath) return { ok: false, code: 'no_audio', error: 'This track has no audio file on disk.' };
  const lines = (timedLines || []).filter((l) => l && Number.isFinite(l.time) && typeof l.text === 'string' && l.text.trim());
  if (!lines.length) return { ok: false, code: 'no_lines', error: 'There are no timed lines to add word times to.' };

  const linesTmp = path.join(os.tmpdir(), `lyrix-fill-${process.pid}-${Date.now()}.json`);
  await fs.writeFile(linesTmp, JSON.stringify(lines), 'utf8');
  const args = ['--fill-words', '--audio', audioPath, '--lines-json', linesTmp, '--model-dir', whisperDir(), '--separate', ...helperCommonArgs(options)];
  // Qwen3 forced aligner unless Whisper was chosen; Whisper is also the fallback when the model is missing.
  if (options.wordAligner !== 'whisper' && qwenAlignerInstalled()) args.push('--aligner', 'qwen3', '--aligner-dir', qwenAlignerDir());
  if (options.language) args.push('--language', String(options.language));
  const res = await runHelperJob(event, args, () => fs.unlink(linesTmp).catch(() => {}));
  if (!res.ok) return res;
  const r = res.result;
  rememberVocals(audioPath, r.vocals);
  return { ok: true, lines: r.lines || [], estimated: r.estimated || 0, aligner: r.aligner || 'whisper', language: r.language, wordsHeard: r.wordsHeard, device: r.device || null, vocals: r.vocals || null };
});

// EXPERIMENT: syllable and sound timings with SOFA, for lines that are already timed.
ipcMain.handle('sofa-refine-start', async (event, audioPath, timedLines) => {
  if (alignChild) return { ok: false, code: 'busy', error: 'Another Auto-Align job is already running.' };
  if (!sofaInstalled()) return { ok: false, code: 'helper_missing', error: 'SOFA is not set up. Run: py -3.12 build_helper.py --setup-sofa --no-build (in the helper folder).' };
  if (typeof audioPath !== 'string' || !audioPath) return { ok: false, code: 'no_audio', error: 'This track has no audio file on disk.' };
  const lines = (timedLines || []).filter((l) => l && Number.isFinite(l.time) && typeof l.text === 'string' && l.text.trim());
  if (!lines.length) return { ok: false, code: 'no_lines', error: 'There are no timed lines.' };
  const linesTmp = path.join(os.tmpdir(), `lyrix-sofa-${process.pid}-${Date.now()}.json`);
  await fs.writeFile(linesTmp, JSON.stringify(lines), 'utf8');
  const script = path.join(__dirname, 'helper', 'sofa_refine.py');
  const args = ['--audio', audioPath, '--lines-json', linesTmp, '--sofa-dir', sofaDir(), '--cache-dir', vocalCacheDir()];
  const res = await runHelperJob(event, args, () => fs.unlink(linesTmp).catch(() => {}), { command: sofaPython(), args: [script] });
  if (!res.ok) return res;
  return { ok: true, lines: res.result.lines || [], skipped: res.result.skipped || [] };
});

// Isolate a song's vocals now (for "listen to vocals only") and remember them.
ipcMain.handle('vocals-isolate', async (event, audioPath, options = {}) => {
  if (alignChild) return { ok: false, code: 'busy', error: 'Another Auto-Align job is already running.' };
  if (!resolveAlignHelper()) return { ok: false, code: 'helper_missing', error: 'The Auto-Align helper is not included in this build.' };
  if (!demucsWeightsInstalled()) return { ok: false, code: 'model_missing', error: 'The built-in vocal model is missing from this build.' };
  if (typeof audioPath !== 'string' || !audioPath) return { ok: false, code: 'no_audio', error: 'This track has no audio file on disk.' };
  const res = await runHelperJob(event, ['--isolate', '--audio', audioPath, '--model-dir', whisperDir(), ...helperCommonArgs({ ...options, useCache: true })]);
  if (!res.ok) return res;
  rememberVocals(audioPath, res.result.vocals);
  return { ok: true, path: res.result.vocals, device: res.result.device || null };
});
ipcMain.handle('vocals-lookup', (event, audioPath) => {
  const p = readVocalIndex()[audioPath];
  return p && fsSync.existsSync(p) ? p : null;
});
ipcMain.handle('vocals-cache-info', () => vocalCacheInfo());
ipcMain.handle('vocals-cache-clear', async () => {
  const before = vocalCacheInfo();
  try {
    for (const f of await fs.readdir(vocalCacheDir())) {
      if (f.endsWith('.wav') || f.endsWith('.part') || f === 'index.json') await withRetry(() => fs.unlink(path.join(vocalCacheDir(), f)));
    }
  } catch (err) { if (err.code !== 'ENOENT') return { ok: false, error: err.message, ...vocalCacheInfo() }; }
  return { ok: true, freed: before.bytes, removed: before.count, ...vocalCacheInfo() };
});

// Does this build/computer have a usable NVIDIA graphics card? Asked once, on demand (it loads PyTorch).
let gpuProbeCache = null;
ipcMain.handle('gpu-probe', () => {
  if (gpuProbeCache) return gpuProbeCache;
  const helper = resolveAlignHelper();
  if (!helper) return { ok: false, error: 'helper_missing' };
  gpuProbeCache = new Promise((resolve) => {
    let out = '', done = false;
    const finish = (v) => { if (!done) { done = true; resolve(v); } };
    let child;
    try { child = spawn(helper.command, [...helper.args, '--probe'], { windowsHide: true, env: helperEnv() }); }
    catch (err) { gpuProbeCache = null; return finish({ ok: false, error: err.message }); }
    const timer = setTimeout(() => { try { child.kill(); } catch {} gpuProbeCache = null; finish({ ok: false, error: 'timed out' }); }, 90000);
    child.stdout.on('data', (d) => { out += d.toString(); });
    child.on('error', (err) => { clearTimeout(timer); gpuProbeCache = null; finish({ ok: false, error: err.message }); });
    child.on('close', () => {
      clearTimeout(timer);
      for (const line of out.split('\n')) {
        try { const m = JSON.parse(line); if (m.type === 'probe') return finish({ ok: true, gpu: !!m.gpu, gpuName: m.gpuName || '', torchCuda: !!m.torchCuda, ct2Gpu: !!m.ct2Gpu }); } catch { /* not json */ }
      }
      gpuProbeCache = null; finish({ ok: false, error: 'no answer from the helper' });
    });
  });
  return gpuProbeCache;
});

app.on('before-quit', () => { if (alignChild) alignChild.kill(); });
