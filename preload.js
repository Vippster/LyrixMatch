const { contextBridge, ipcRenderer, webUtils } = require('electron');

contextBridge.exposeInMainWorld('lyrix', {
  // File pickers — return absolute path(s), or [] / null if cancelled.
  pickAudioFiles: () => ipcRenderer.invoke('pick-audio-files'),
  pickFolder: () => ipcRenderer.invoke('pick-folder'),
  listAudioFilesRecursive: (folderPath) => ipcRenderer.invoke('list-audio-files-recursive', folderPath),

  // Raw file I/O — no permission prompts, ever; this is a trusted local process.
  readFile: (filePath) => ipcRenderer.invoke('read-file', filePath),
  writeFile: (filePath, arrayBuffer, opts) => ipcRenderer.invoke('write-file', filePath, arrayBuffer, opts),
  // Auto-Align — Demucs vocal isolation + Whisper large-v3-turbo, both built into the app.
  // Returns a start time per lyric line; progress events stream while it works.
  autoAlignStatus: () => ipcRenderer.invoke('auto-align-status'),
  autoAlignStart: (audioPath, lyricLines, options) => ipcRenderer.invoke('auto-align-start', audioPath, lyricLines, options),
  dictateStart: (audioPath, options) => ipcRenderer.invoke('dictate-start', audioPath, options),
  fillWordsStart: (audioPath, timedLines, options) => ipcRenderer.invoke('fill-words-start', audioPath, timedLines, options),
  // Remembered vocals (per-song cache) + listen-to-vocals-only + graphics-card check.
  vocalsIsolate: (audioPath, options) => ipcRenderer.invoke('vocals-isolate', audioPath, options),
  vocalsLookup: (audioPath) => ipcRenderer.invoke('vocals-lookup', audioPath),
  vocalsCacheInfo: () => ipcRenderer.invoke('vocals-cache-info'),
  vocalsCacheClear: () => ipcRenderer.invoke('vocals-cache-clear'),
  gpuProbe: () => ipcRenderer.invoke('gpu-probe'),
  autoAlignCancel: () => ipcRenderer.invoke('auto-align-cancel'),
  onAutoAlignProgress: (callback) => {
    const handler = (_e, msg) => callback(msg);
    ipcRenderer.on('auto-align-progress', handler);
    return () => ipcRenderer.removeListener('auto-align-progress', handler);
  },

  // AI add-ons (Settings › AI add-ons): optional downloads of the helper runtime and models.
  addonsStatus: () => ipcRenderer.invoke('addons-status'),
  addonsInstall: (packs, variant, fromFile) => ipcRenderer.invoke('addons-install', packs, variant, fromFile),
  addonsCancel: () => ipcRenderer.invoke('addons-cancel'),
  addonsRemove: (pack) => ipcRenderer.invoke('addons-remove', pack),
  addonsAddFiles: () => ipcRenderer.invoke('addons-add-files'),
  addonsSetupChoice: () => ipcRenderer.invoke('addons-setup-choice'),
  onAddonsProgress: (callback) => {
    const handler = (_e, msg) => callback(msg);
    ipcRenderer.on('addons-progress', handler);
    return () => ipcRenderer.removeListener('addons-progress', handler);
  },

  // In-app updates from the project's GitHub releases.
  appVersion: () => ipcRenderer.invoke('app-version'),
  updateCheck: () => ipcRenderer.invoke('update-check'),
  updateDownload: () => ipcRenderer.invoke('update-download'),
  updateCancel: () => ipcRenderer.invoke('update-cancel'),
  updateRun: () => ipcRenderer.invoke('update-run'),
  onUpdateProgress: (callback) => {
    const handler = (_e, msg) => callback(msg);
    ipcRenderer.on('update-progress', handler);
    return () => ipcRenderer.removeListener('update-progress', handler);
  },

  saveFileAs: (suggestedName, arrayBuffer) => ipcRenderer.invoke('save-file-as', suggestedName, arrayBuffer),

  // Recovers the absolute disk path of a File object handed to the renderer
  // by a native drag-and-drop. webUtils is safe to call directly from a
  // preload script (no IPC round-trip needed).
  getPathForFile: (file) => webUtils.getPathForFile(file),

  // Native app-menu commands (File > Clear Cache…, Edit > Keybinds…) —
  // registers a listener and fires it whenever that menu item is clicked.
  onClearCacheRequested: (callback) => ipcRenderer.on('menu:clear-cache', callback),
  onOpenKeybindsRequested: (callback) => ipcRenderer.on('menu:open-keybinds', callback),
  onOpenSettingsRequested: (callback) => ipcRenderer.on('menu:open-settings', callback),

  // Proof-of-work solving for lrclib publish — brute-forced with Node's
  // synchronous crypto in the main process instead of the browser's async
  // crypto.subtle, which is dramatically faster for this (see main.js).
  solveProofOfWork: (prefix, target) => ipcRenderer.invoke('solve-pow', prefix, target),

  // Network passthrough — runs in the main process, so it's not subject to
  // the renderer's CORS / Private Network Access restrictions.
  networkFetch: (url, options, timeoutMs) => ipcRenderer.invoke('network-fetch', url, options, timeoutMs),

  // Settings > "Warn before quitting with unsaved work" — only the main
  // process can intercept the window close event, so the renderer just
  // keeps it informed of the current preference and dirty state.
  setWarnBeforeClose: (enabled) => ipcRenderer.send('set-warn-before-close', enabled),
  reportUnsavedState: (unsaved) => ipcRenderer.send('report-unsaved-state', unsaved),

  // Settings > Window (full screen / remember size & position / always on
  // top) — these live in a small main-process-owned file rather than the
  // renderer's localStorage, since they need to be applied before the
  // window (and therefore the renderer) even exists.
  getWindowSettings: () => ipcRenderer.invoke('get-window-settings'),
  setWindowSettings: (partial) => ipcRenderer.invoke('set-window-settings', partial),

  // App config — first-run setup, projects folder, recent projects list.
  getAppConfig: () => ipcRenderer.invoke('get-app-config'),
  setAppConfig: (partial) => ipcRenderer.invoke('set-app-config', partial),
  pickProjectsFolder: () => ipcRenderer.invoke('pick-projects-folder'),
  ensureProjectsFolder: (folderPath) => ipcRenderer.invoke('ensure-projects-folder', folderPath),

  // Project save/open — a project is a real, named .json file on disk.
  // save-project-as always shows a dialog (first save, or explicit "Save
  // As"); save-project-to-path silently overwrites a file already known to
  // be the currently-open project.
  saveProjectAs: (suggestedName, jsonString) => ipcRenderer.invoke('save-project-as', suggestedName, jsonString),
  saveProjectToPath: (filePath, jsonString) => ipcRenderer.invoke('save-project-to-path', filePath, jsonString),
  openProjectDialog: () => ipcRenderer.invoke('open-project-dialog'),
  readProjectFile: (filePath) => ipcRenderer.invoke('read-project-file', filePath),
  takeLaunchProject: () => ipcRenderer.invoke('take-launch-project'),

  // Native app-menu commands for the project system.
  onSaveProjectRequested: (callback) => ipcRenderer.on('menu:save-project', callback),
  onSaveProjectAsRequested: (callback) => ipcRenderer.on('menu:save-project-as', callback),
  onOpenProjectRequested: (callback) => ipcRenderer.on('menu:open-project', callback),
  onOpenRecentProjectRequested: (callback) => ipcRenderer.on('menu:open-recent-project', (event, filePath) => callback(filePath)),
});
