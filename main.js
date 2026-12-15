const { app, BrowserWindow, ipcMain, dialog, Menu, shell, screen } = require('electron');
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
  // Saved bounds are the un-maximised size; a window that no longer fits a screen's work area
  // (monitor unplugged, or an old save of a maximised window) falls back to a centred default.
  const saved = windowSettings.rememberWindowBounds && windowSettings.lastBounds;
  const fits = saved && screen.getAllDisplays().some(({ workArea: a }) =>
    saved.x >= a.x && saved.y >= a.y && saved.x + saved.width <= a.x + a.width && saved.y + saved.height <= a.y + a.height);
  const bounds = fits ? saved : { width: 1440, height: 900 };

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
  if (windowSettings.rememberWindowBounds && windowSettings.maximized && !windowSettings.alwaysFullScreen) mainWindow.maximize();
  mainWindow.loadFile(path.join(__dirname, 'renderer', 'index.html'));

  // Electron shows no right-click menu of its own: give text boxes and selected text the usual one.
  // (The page's own menus call preventDefault, so this never fires on top of them.)
  mainWindow.webContents.on('context-menu', (_e, p) => {
    if (!p.isEditable && !p.selectionText) return;
    const fixes = (p.dictionarySuggestions || []).map(w => ({ label: w, click: () => mainWindow.webContents.replaceMisspelling(w) }));
    const edit = p.isEditable
      ? [{ role: 'undo' }, { role: 'redo' }, { type: 'separator' }, { role: 'cut' }, { role: 'copy' }, { role: 'paste' }, { type: 'separator' }, { role: 'selectAll' }]
      : [{ role: 'copy' }];
    Menu.buildFromTemplate([...fixes, ...(fixes.length ? [{ type: 'separator' }] : []), ...edit]).popup({ window: mainWindow });
  });

  // Persist size/position as the window is moved/resized, so next launch
  // can restore it — only while "remember window size & position" is on,
  // and skipped while full-screen (that's not a meaningful "bounds" to save).
  const persistBounds = () => {
    if (!windowSettings.rememberWindowBounds || mainWindow.isFullScreen()) return;
    windowSettings.lastBounds = mainWindow.getNormalBounds();
    windowSettings.maximized = mainWindow.isMaximized();
    saveWindowSettings(windowSettings);
  };
  mainWindow.on('resize', persistBounds);
  mainWindow.on('move', persistBounds);
  mainWindow.on('maximize', persistBounds);
  mainWindow.on('unmaximize', persistBounds);

  mainWindow.on('close', async (e) => {
    if (forceClose) return;
    // Work that lives only in the local cache: offer to save it as a project first.
    if (!projectAsked) {
      e.preventDefault();
      const ask = (code) => Promise.race([mainWindow.webContents.executeJavaScript(code, true), new Promise((r) => setTimeout(() => r(null), 3000))]).catch(() => null);
      const st = await ask('window.lyrixProjectState ? window.lyrixProjectState() : null');
      if (st && st.work && !st.saved) {
        const c = dialog.showMessageBoxSync(mainWindow, {
          type: 'question', title: 'LyrixMatch', buttons: ['Save as Project…', "Don't Save", 'Cancel'], defaultId: 0, cancelId: 2,
          message: "This isn't saved as a project. Would you like to save it?",
          detail: "Your songs and timing are only kept in LyrixMatch's own cache. A project file (.lxp) keeps them safe and opens with a double-click.",
        });
        if (c === 2) return;
        if (c === 0 && !(await ask('window.lyrixSaveBeforeClose()'))) return;
      }
      projectAsked = true;
      mainWindow.close();
      return;
    }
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
      } else projectAsked = false;
    }
  });
}

// One LyrixMatch at a time: a second copy could not open the saved data (the first holds it) and
// froze. Double-clicking an .lxp while the app runs hands the file to the open window instead.
const projectArg = (argv) => argv.slice(1).find((a) => /\.lxp$/i.test(a) && fsSync.existsSync(a)) || null;
let launchProject = projectArg(process.argv);
if (!app.requestSingleInstanceLock()) app.quit();
app.on('second-instance', (_e, argv) => {
  if (!mainWindow) return;
  if (mainWindow.isMinimized()) mainWindow.restore();
  mainWindow.focus();
  const file = projectArg(argv);
  if (file) mainWindow.webContents.send('menu:open-recent-project', file);
});
// The project the app was started with (double-clicked), handed over once.
ipcMain.handle('take-launch-project', () => { const f = launchProject; launchProject = null; return f; });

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
let projectAsked = false;   // the "save as a project?" question was answered for this close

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
// The AI parts are add-ons (Settings › AI add-ons), installed per user under addonsRoot():
//   runtime/lyrix-align/lyrix-align[.exe]          the Python helper (PyInstaller onedir; CPU or NVIDIA build)
//   models/whisper-turbo/                          Whisper large-v3-turbo (faster-whisper format): timing, matching and dictation
//   models/demucs/hub/checkpoints/*.th             Demucs htdemucs weights
//   models/qwen3-forced-aligner/                   Qwen3-ForcedAligner-0.6B: word and syllable timings
// Each part is looked for there first, then where a development checkout keeps it (helper/dist,
// helper/model) or an older all-in-one installer put it (<resources>/helper, <resources>/models).
// In development the helper also falls back to running helper/align.py with the system Python.
const { spawn } = require('child_process');
const os = require('os');

let alignChild = null;
let alignCancelled = false;

const isWin = process.platform === 'win32';
// LOCALAPPDATA, not the roaming userData folder: these are gigabytes and belong to this PC.
const addonsRoot = () => path.join(process.env.LOCALAPPDATA || app.getPath('userData'), 'LyrixMatch', 'addons');
const bundledModels = () => (app.isPackaged ? path.join(process.resourcesPath, 'models') : path.join(__dirname, 'helper', 'model'));
// An add-on folder only appears once its download is complete and checked, so existing = usable.
const modelDir = (name) => [path.join(addonsRoot(), 'models', name), path.join(bundledModels(), name)].find((d) => fsSync.existsSync(d))
  || path.join(addonsRoot(), 'models', name);
const turboDir = () => modelDir('whisper-turbo');
const whisperDir = turboDir; // one speech model for everything: timing, matching and dictation
const demucsHome = () => modelDir('demucs');
const qwenAlignerDir = () => modelDir('qwen3-forced-aligner'); // Qwen3-ForcedAligner-0.6B: word timings

function resolveAlignHelper() {
  const exe = isWin ? 'lyrix-align.exe' : 'lyrix-align';
  const roots = [path.join(addonsRoot(), 'runtime'),
    app.isPackaged ? path.join(process.resourcesPath, 'helper') : path.join(__dirname, 'helper', 'dist')];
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

// ── AI add-ons: download, check and install the helper runtime and models ──
// addons.json (written by helper/release.py, shipped with the app) lists every part: where each
// file comes from, its size and SHA-256. A part is downloaded into addons/downloads (a .part file
// resumes after a cancel or a dropped connection), checked, unpacked into addons/staging, and only
// then moved to its place, so a half-finished install is never picked up. "Install from file"
// copies files the user downloaded by hand into addons/downloads; the same checks then apply.
const { once } = require('events');
let addonsAbort = null;

function addonsManifest() {
  // LYRIX_ADDONS_JSON: a test manifest (tools/check-addons.js); development copies only.
  const file = (!app.isPackaged && process.env.LYRIX_ADDONS_JSON) || path.join(__dirname, 'addons.json');
  return JSON.parse(fsSync.readFileSync(file, 'utf8'));
}
const runtimeVariantFile = () => path.join(addonsRoot(), 'runtime', 'variant.txt');
// The installed runtime keeps the SHA-256 of the zip it came from, so a newer helper in addons.json is noticed.
const runtimeStampFile = () => path.join(addonsRoot(), 'runtime', 'zip.sha256');
const zipStamp = (part) => (part.zip || []).map((f) => f.sha256).join('\n');
function addonsInstalled() {
  let variant = null, stamp = null;
  try { variant = fsSync.readFileSync(runtimeVariantFile(), 'utf8').trim(); } catch { /* not from an add-on */ }
  try { stamp = fsSync.readFileSync(runtimeStampFile(), 'utf8').trim(); } catch { /* installed before 2.2.0: no stamp */ }
  const want = variant && addonsManifest().parts[`runtime-${variant}`];
  return {
    runtime: !!resolveAlignHelper(), runtimeVariant: variant,
    // A runtime with no variant is a development build or an old all-in-one install: nothing to update.
    runtimeCurrent: !variant || (!!want && stamp === zipStamp(want)),
    'whisper-turbo': whisperInstalled(), demucs: demucsWeightsInstalled(), 'qwen3-forced-aligner': qwenAlignerInstalled(),
  };
}
// Every file the part needs, as { name in downloads, file entry }.
function partFiles(key, part) {
  return [...(part.zip || []).map((f, i) => ({ key, name: `${key}.zip.${String(i + 1).padStart(3, '0')}`, f })),
    ...(part.wheels || []).map((f, i) => ({ key, name: `${key}--wheel-${i + 1}.whl`, f, wheel: true })),
    ...(part.files || []).map((f) => ({ key, name: `${key}--${f.path.replace(/[\\/]/g, '--')}`, f }))];
}

async function sha256File(file) {
  const h = crypto.createHash('sha256');
  for await (const chunk of fsSync.createReadStream(file)) h.update(chunk);
  return h.digest('hex');
}

// Downloads f.url to target (resuming target.part), then checks its size and SHA-256.
async function downloadChecked(f, target, signal, onBytes) {
  if (fsSync.existsSync(target)) return onBytes(f.size);
  const part = target + '.part';
  let have = 0;
  try { have = fsSync.statSync(part).size; } catch { /* nothing yet */ }
  if (have > f.size) { await fs.rm(part); have = 0; }
  onBytes(have);
  if (have < f.size) {
    const res = await fetch(f.url, { signal, headers: have ? { Range: `bytes=${have}-` } : {} });
    if (!res.ok) throw new Error(`Download failed (${res.status} ${res.statusText}): ${f.url}`);
    if (have && res.status !== 206) { onBytes(-have); have = 0; } // the server ignored the range: start over
    const out = fsSync.createWriteStream(part, { flags: have ? 'a' : 'w' });
    try {
      for await (const chunk of res.body) {
        if (!out.write(chunk)) await once(out, 'drain');
        onBytes(chunk.length);
      }
    } finally {
      await new Promise((resolve) => out.end(resolve));
    }
  }
  if (fsSync.statSync(part).size !== f.size || (await sha256File(part)) !== f.sha256) {
    await fs.rm(part, { force: true });
    throw new Error(`A downloaded file did not match its checksum and was deleted: ${f.url}. Try again.`);
  }
  await withRetry(() => fs.rename(part, target));
}

function runTar(args) {
  return new Promise((resolve, reject) => {
    // Windows 10+ ships bsdtar, which reads zip files.
    const p = spawn(isWin ? path.join(process.env.SystemRoot || 'C:\\Windows', 'System32', 'tar.exe') : 'tar', args, { windowsHide: true });
    let err = '';
    p.stderr.on('data', (d) => { err += d; });
    p.on('error', reject);
    p.on('close', (code) => (code === 0 ? resolve() : reject(new Error(`Unpacking failed: ${err.trim() || 'tar exit ' + code}`))));
  });
}

// Wheels whose DLLs are already installed in dest with the SHA-256s addons.json lists (f.files), so a
// runtime update can keep them instead of downloading PyTorch again (2.6 GB for NVIDIA).
async function reusableWheels(dest, part, key, progress) {
  const keep = new Set();
  for (const f of part.wheels || []) {
    if (!f.files) continue;
    progress({ part: key, stage: 'checking' });
    const dir = path.join(dest, f.to);
    let ok = true;
    for (const [name, sha] of Object.entries(f.files)) {
      if (!fsSync.existsSync(path.join(dir, name)) || (await sha256File(path.join(dir, name))) !== sha) { ok = false; break; }
    }
    if (ok) keep.add(f);
  }
  return keep;
}

async function installPart(key, part, signal, progress) {
  const root = addonsRoot(), dl = path.join(root, 'downloads'), staging = path.join(root, 'staging', key);
  await fs.mkdir(dl, { recursive: true });
  const keep = await reusableWheels(path.join(root, part.dest), part, key, progress);
  const files = partFiles(key, part).filter((x) => !(x.wheel && keep.has(x.f)));
  const total = files.reduce((n, x) => n + x.f.size, 0);
  let done = 0;
  for (const { name, f } of files) {
    await downloadChecked(f, path.join(dl, name), signal, (n) => { done += n; progress({ part: key, stage: 'downloading', done, total }); });
  }
  progress({ part: key, stage: 'installing', done: total, total });
  await fs.rm(staging, { recursive: true, force: true });
  await fs.mkdir(staging, { recursive: true });
  const zips = files.filter((x) => x.name.includes('.zip.')).map((x) => path.join(dl, x.name));
  if (zips.length) {
    let zip = zips[0];
    if (zips.length > 1) { // split to stay under GitHub's 2 GB per-file limit: the parts joined are the zip
      zip = path.join(dl, `${key}.zip`);
      const out = fsSync.createWriteStream(zip);
      for (const z of zips) for await (const chunk of fsSync.createReadStream(z)) if (!out.write(chunk)) await once(out, 'drain');
      await new Promise((resolve) => out.end(resolve));
    }
    await runTar(['-xf', zip, '-C', staging]);
    if (zip !== zips[0]) await fs.rm(zip, { force: true });
  }
  // A wheel is a zip from the library's own server (PyTorch): only one folder of it is taken.
  for (const { name, f } of files.filter((x) => x.wheel)) {
    const tmp = path.join(staging, '.wheel');
    await fs.mkdir(tmp, { recursive: true });
    await runTar(['-xf', path.join(dl, name), '-C', tmp, f.from + (f.pattern || '*')]);
    const to = path.join(staging, f.to);
    await fs.mkdir(path.dirname(to), { recursive: true });
    await withRetry(() => fs.rename(path.join(tmp, f.from), to));
    for (const skip of f.skip || []) await fs.rm(path.join(to, skip), { force: true });
    await fs.rm(tmp, { recursive: true, force: true });
  }
  for (const { name, f } of files.filter((x) => !x.name.includes('.zip.') && !x.wheel)) {
    const to = path.join(staging, f.path);
    await fs.mkdir(path.dirname(to), { recursive: true });
    await withRetry(() => fs.copyFile(path.join(dl, name), to));
  }
  // Kept wheels: hard links to the installed DLLs (no copy, no extra space); the old folder goes below.
  for (const f of keep) {
    const from = path.join(root, part.dest, f.to), to = path.join(staging, f.to);
    await fs.mkdir(to, { recursive: true });
    for (const name of Object.keys(f.files)) {
      await fs.link(path.join(from, name), path.join(to, name)).catch(() => fs.copyFile(path.join(from, name), path.join(to, name)));
    }
  }
  if (part.variant) {
    await fs.writeFile(path.join(staging, 'variant.txt'), part.variant);
    await fs.writeFile(path.join(staging, 'zip.sha256'), zipStamp(part));
  }
  // Swap in: the old copy (if any) is moved aside first and deleted only once the new one is in place.
  const dest = path.join(root, part.dest), old = dest + '.old';
  await fs.mkdir(path.dirname(dest), { recursive: true });
  await fs.rm(old, { recursive: true, force: true });
  if (fsSync.existsSync(dest)) await withRetry(() => fs.rename(dest, old));
  await withRetry(() => fs.rename(staging, dest));
  await fs.rm(old, { recursive: true, force: true });
  for (const { name } of files) await fs.rm(path.join(dl, name), { force: true });
}

// Part keys for a pack: "line" = runtime + Whisper + Demucs, "word" = Qwen3 (needs "line").
function packParts(manifest, pack, variant) {
  return manifest.packs[pack].parts.map((p) => (p === 'runtime' ? `runtime-${variant}` : p));
}

ipcMain.handle('addons-status', () => {
  const manifest = addonsManifest();
  return { manifest, installed: addonsInstalled(), root: addonsRoot(), busy: !!addonsAbort, nvidia: hasNvidiaGpu() };
});

let nvidiaGpu = null;
function hasNvidiaGpu() { return nvidiaGpu; }
app.whenReady().then(() => app.getGPUInfo('basic')
  .then((info) => { nvidiaGpu = (info.gpuDevice || []).some((g) => g.vendorId === 0x10de); })
  .catch(() => { nvidiaGpu = false; }));

// Installs the given packs ("line", "word") with the chosen runtime ("cpu" or "nvidia").
// Parts already installed are skipped unless the runtime variant changes.
ipcMain.handle('addons-install', async (event, packs, variant, fromFile = []) => {
  if (addonsAbort || alignChild) return { ok: false, error: 'Something else is running. Try again when it has finished.' };
  const manifest = addonsManifest();
  if (!['cpu', 'nvidia'].includes(variant) || !packs.every((p) => manifest.packs[p])) return { ok: false, error: 'Unknown add-on.' };
  const installed = addonsInstalled();
  const keys = [...new Set(packs.flatMap((p) => packParts(manifest, p, variant)))]
    // fromFile: parts picked with Install from file go in even over an installed copy (the person chose that file).
    .filter((k) => (Array.isArray(fromFile) && fromFile.includes(k)) || (k.startsWith('runtime-') ? installed.runtimeVariant !== variant || !installed.runtime || !installed.runtimeCurrent : !installed[k]));
  addonsAbort = new AbortController();
  const send = (msg) => { if (!event.sender.isDestroyed()) event.sender.send('addons-progress', msg); };
  try {
    for (const key of keys) await installPart(key, manifest.parts[key], addonsAbort.signal, send);
    gpuProbeCache = null;
    return { ok: true, installed: keys };
  } catch (err) {
    if (addonsAbort.signal.aborted) return { ok: false, cancelled: true, error: 'Cancelled. Downloaded parts are kept, so installing again carries on where it stopped.' };
    return { ok: false, error: err.message };
  } finally {
    addonsAbort = null;
  }
});

// In-app updates: the newest release of this repository on GitHub. Only its setup.exe is downloaded,
// only over https from this repository's release downloads, and it must match GitHub's SHA-256.
const UPDATE_REPO = 'Vippster/LyrixMatch';
let updateFound = null, updateAbort = null;
const versionParts = (v) => (/^v?(\d+)\.(\d+)\.(\d+)$/.exec(String(v || '').trim()) || []).slice(1).map(Number);
function isNewer(a, b) {   // is version a newer than version b?
  const x = versionParts(a), y = versionParts(b);
  if (x.length !== 3 || y.length !== 3) return false;
  for (let i = 0; i < 3; i++) if (x[i] !== y[i]) return x[i] > y[i];
  return false;
}
// For testing a development copy only: pretend to be an older version, so the current release looks new.
const runningVersion = () => (!app.isPackaged && process.env.LYRIX_PRETEND_VERSION) || app.getVersion();
ipcMain.handle('update-check', async () => {
  try {
    const res = await fetch(`https://api.github.com/repos/${UPDATE_REPO}/releases/latest`, {
      headers: { Accept: 'application/vnd.github+json', 'User-Agent': 'LyrixMatch-updater' }, signal: AbortSignal.timeout(10000),
    });
    if (!res.ok) return { available: false, current: runningVersion(), error: `GitHub answered ${res.status}` };
    const rel = await res.json(), tag = String(rel.tag_name || '');
    if (rel.draft || rel.prerelease || !isNewer(tag, runningVersion())) return { available: false, current: runningVersion(), latest: tag.replace(/^v/, '') };
    const asset = (rel.assets || []).find((a) => /^LyrixMatch-Setup-\d+\.\d+\.\d+\.exe$/.test(a.name));
    const expected = asset && `https://github.com/${UPDATE_REPO}/releases/download/${encodeURIComponent(tag)}/${encodeURIComponent(asset.name)}`;
    const sha = asset && /^sha256:([0-9a-f]{64})$/.exec(asset.digest || '');
    if (!asset || asset.browser_download_url !== expected || !sha || !(asset.size > 0)) return { available: false, current: runningVersion(), error: 'The new release has no usable setup file.' };
    updateFound = { version: tag.replace(/^v/, ''), name: asset.name, url: expected, size: asset.size, sha256: sha[1] };
    return { available: true, current: runningVersion(), version: updateFound.version, size: asset.size, notes: String(rel.body || '').slice(0, 4000), page: rel.html_url };
  } catch (err) {
    return { available: false, current: runningVersion(), error: err.name === 'TimeoutError' ? 'GitHub did not answer in time' : 'No connection to GitHub' };
  }
});
// Downloads the setup file found by update-check (resuming if stopped) and checks it; returns its path.
ipcMain.handle('update-download', async (event) => {
  if (!updateFound) return { ok: false, error: 'Check for updates first.' };
  if (updateAbort) return { ok: false, error: 'Already downloading.' };
  const dir = path.join(os.tmpdir(), 'LyrixMatch-update'), target = path.join(dir, updateFound.name);
  updateAbort = new AbortController();
  let got = 0;
  try {
    await fs.mkdir(dir, { recursive: true });
    await downloadChecked(updateFound, target, updateAbort.signal, (n) => {
      got += n;
      if (!event.sender.isDestroyed()) event.sender.send('update-progress', { got, total: updateFound.size });
    });
    return { ok: true, file: target };
  } catch (err) {
    return { ok: false, cancelled: updateAbort.signal.aborted, error: updateAbort.signal.aborted ? 'Cancelled.' : err.message };
  } finally { updateAbort = null; }
});
ipcMain.handle('app-version', () => app.getVersion());
ipcMain.handle('update-cancel', () => { if (updateAbort) updateAbort.abort(); return true; });
// Starts the downloaded setup and closes the app so the installer can replace it.
ipcMain.handle('update-run', async () => {
  const file = updateFound && path.join(os.tmpdir(), 'LyrixMatch-update', updateFound.name);
  if (!file || !fsSync.existsSync(file) || (await sha256File(file)) !== updateFound.sha256) return { ok: false, error: 'Download the update first.' };
  if (!app.isPackaged && process.env.LYRIX_PRETEND_VERSION) return { ok: false, error: `Test copy: the installer was not started (${file}).` };
  spawn(file, [], { detached: true, stdio: 'ignore' }).unref();
  setTimeout(() => app.quit(), 300);
  return { ok: true };
});

// The installer's add-ons page leaves its choice here; the app acts on it once, at first start.
ipcMain.handle('addons-setup-choice', async () => {
  const file = path.join(addonsRoot(), 'setup-choice.json');
  try {
    const choice = JSON.parse(await fs.readFile(file, 'utf8'));
    await fs.rm(file, { force: true });
    return choice;
  } catch { return null; }
});

ipcMain.handle('addons-cancel', () => { if (addonsAbort) addonsAbort.abort(); return true; });

// Removes a pack's parts. Removing "line" also removes the runtime, which "word" needs too.
ipcMain.handle('addons-remove', async (_event, pack) => {
  if (addonsAbort || alignChild) return { ok: false, error: 'Something else is running. Try again when it has finished.' };
  const manifest = addonsManifest();
  if (!manifest.packs[pack]) return { ok: false, error: 'Unknown add-on.' };
  const dests = new Set(manifest.packs[pack].parts.map((p) => (p === 'runtime' ? 'runtime' : manifest.parts[p].dest)));
  for (const d of dests) await withRetry(() => fs.rm(path.join(addonsRoot(), d), { recursive: true, force: true }));
  gpuProbeCache = null;
  return { ok: true };
});

// "Install from file": the user picks files downloaded by hand (from the release page, Hugging Face
// or Meta). Each one that matches a file in addons.json by size goes into addons/downloads, where the
// install then checks its SHA-256 as if it had been downloaded. Returns how many were recognised.
ipcMain.handle('addons-add-files', async () => {
  const pick = await dialog.showOpenDialog(mainWindow, { title: 'Choose downloaded add-on files', properties: ['openFile', 'multiSelections'] });
  if (pick.canceled) return { ok: false, cancelled: true };
  const manifest = addonsManifest(), dl = path.join(addonsRoot(), 'downloads');
  await fs.mkdir(dl, { recursive: true });
  let matched = 0;
  const parts = new Set();
  for (const file of pick.filePaths) {
    const size = fsSync.statSync(file).size;
    const candidates = Object.entries(manifest.parts).flatMap(([key, part]) => partFiles(key, part)).filter((x) => x.f.size === size);
    if (!candidates.length) continue;
    const sum = await sha256File(file);
    for (const c of candidates.filter((x) => x.f.sha256 === sum)) {
      await withRetry(() => fs.copyFile(file, path.join(dl, c.name)));
      matched++; parts.add(c.key);
    }
  }
  return { ok: true, matched, picked: pick.filePaths.length, parts: [...parts] };
});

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
  return { ready: helper && whisper && demucs, helper, whisper, demucs, missing, dictation, dictationReady: helper && dictation && demucs, dictationMissing, qwenAligner: qwenAlignerInstalled() };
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
  if (!helper) return { ok: false, code: 'helper_missing', error: 'The AI runtime is not installed. Add it in Settings › AI add-ons.' };
  if (!whisperInstalled() || !demucsWeightsInstalled()) return { ok: false, code: 'model_missing', error: 'The speech or vocal model is not installed. Add it in Settings › AI add-ons.' };
  if (typeof audioPath !== 'string' || !audioPath) return { ok: false, code: 'no_audio', error: 'This track has no audio file on disk.' };

  const lyricsTmp = path.join(os.tmpdir(), `lyrix-align-${process.pid}-${Date.now()}.txt`);
  await fs.writeFile(lyricsTmp, (lyricLines || []).join('\n'), 'utf8');
  const args = ['--audio', audioPath, '--lyrics', lyricsTmp, '--model-dir', whisperDir(), '--separate', ...helperCommonArgs(options)];
  if (options.language) args.push('--language', String(options.language));
  // Re-align one line: only listen to the stretch of the song around it.
  if (Number.isFinite(options.windowStart)) args.push('--window-start', String(Math.max(0, options.windowStart)));
  if (Number.isFinite(options.windowEnd)) args.push('--window-end', String(options.windowEnd));
  // Lines + words: the same run goes on to time each line's words (and syllables) with the Qwen3
  // aligner, on the vocals it has just isolated. Without that model the line result's own
  // (Whisper) word times are all there is.
  const thenWords = !!options.thenWords && options.wordAligner !== 'whisper' && qwenAlignerInstalled();
  if (thenWords) {
    args.push('--then-words', '--aligner-dir', qwenAlignerDir());
    if (options.syllables !== false) args.push('--syllables');
  }

  const res = await runHelperJob(event, args, () => fs.unlink(lyricsTmp).catch(() => {}));
  if (!res.ok) return res;
  const r = res.result;
  rememberVocals(audioPath, r.vocals);
  const out = { ok: true, lines: r.lines, language: r.language, wordsHeard: r.wordsHeard, heardPreview: r.heardPreview || '', device: r.device || null, vocals: r.vocals || null };
  if (thenWords) {
    const w = r.words;
    out.words = w ? { lines: w.lines || [], estimated: w.estimated || 0, aligner: w.aligner || 'qwen3', syllableWords: w.syllableWords || 0 } : null;
    out.wordsError = r.wordsError || (w ? null : 'The word pass did not run.');
  }
  return out;
});

// Dictation: Demucs isolates the vocals, Whisper large-v3-turbo writes the lyrics, and its own
// word times become the line times.
ipcMain.handle('dictate-start', async (event, audioPath, options = {}) => {
  if (alignChild) return { ok: false, code: 'busy', error: 'Another Auto-Align job is already running.' };
  const helper = resolveAlignHelper();
  if (!helper) return { ok: false, code: 'helper_missing', error: 'The AI runtime is not installed. Add it in Settings › AI add-ons.' };
  if (!turboInstalled() || !demucsWeightsInstalled()) return { ok: false, code: 'model_missing', error: 'The speech or vocal model is not installed. Add it in Settings › AI add-ons.' };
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
  if (!helper) return { ok: false, code: 'helper_missing', error: 'The AI runtime is not installed. Add it in Settings › AI add-ons.' };
  if (!whisperInstalled() || !demucsWeightsInstalled()) return { ok: false, code: 'model_missing', error: 'The speech or vocal model is not installed. Add it in Settings › AI add-ons.' };
  if (typeof audioPath !== 'string' || !audioPath) return { ok: false, code: 'no_audio', error: 'This track has no audio file on disk.' };
  const lines = (timedLines || []).filter((l) => l && Number.isFinite(l.time) && typeof l.text === 'string' && l.text.trim());
  if (!lines.length) return { ok: false, code: 'no_lines', error: 'There are no timed lines to add word times to.' };

  const linesTmp = path.join(os.tmpdir(), `lyrix-fill-${process.pid}-${Date.now()}.json`);
  await fs.writeFile(linesTmp, JSON.stringify(lines), 'utf8');
  const args = ['--fill-words', '--audio', audioPath, '--lines-json', linesTmp, '--model-dir', whisperDir(), '--separate', ...helperCommonArgs(options)];
  // Qwen3 forced aligner unless Whisper was chosen; Whisper is also the fallback when the model is missing.
  if (options.wordAligner !== 'whisper' && qwenAlignerInstalled()) {
    args.push('--aligner', 'qwen3', '--aligner-dir', qwenAlignerDir());
    if (options.syllables !== false) args.push('--syllables');
    if (options.fixOffset) args.push('--fix-offset');
  }
  if (options.language) args.push('--language', String(options.language));
  const res = await runHelperJob(event, args, () => fs.unlink(linesTmp).catch(() => {}));
  if (!res.ok) return res;
  const r = res.result;
  rememberVocals(audioPath, r.vocals);
  return { ok: true, lines: r.lines || [], lineShift: Number(r.lineShift) || 0, estimated: r.estimated || 0, aligner: r.aligner || 'whisper', syllableWords: r.syllableWords || 0, language: r.language, wordsHeard: r.wordsHeard, device: r.device || null, vocals: r.vocals || null };
});

// Isolate a song's vocals now (for "listen to vocals only") and remember them.
ipcMain.handle('vocals-isolate', async (event, audioPath, options = {}) => {
  if (alignChild) return { ok: false, code: 'busy', error: 'Another Auto-Align job is already running.' };
  if (!resolveAlignHelper()) return { ok: false, code: 'helper_missing', error: 'The AI runtime is not installed. Add it in Settings › AI add-ons.' };
  if (!demucsWeightsInstalled()) return { ok: false, code: 'model_missing', error: 'The vocal model is not installed. Add it in Settings › AI add-ons.' };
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
