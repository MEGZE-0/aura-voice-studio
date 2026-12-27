const { app, BrowserWindow, ipcMain } = require('electron');
const { spawn } = require('child_process');
const { autoUpdater } = require('electron-updater');
const http = require('http');
const path = require('path');

let serverProc = null;
let serverOwned = false;
let mainWindow = null;

function sendUpdateStatus(payload) {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send('update-status', payload);
  }
}

function setupAutoUpdater() {
  if (!app.isPackaged) return;
  autoUpdater.autoDownload = true;
  autoUpdater.autoInstallOnAppQuit = true;

  autoUpdater.on('checking-for-update', () => sendUpdateStatus({ status: 'checking' }));
  autoUpdater.on('update-available', (info) =>
    sendUpdateStatus({ status: 'available', version: info.version })
  );
  autoUpdater.on('update-not-available', (info) =>
    sendUpdateStatus({ status: 'up-to-date', version: info.version })
  );
  autoUpdater.on('download-progress', (p) =>
    sendUpdateStatus({ status: 'downloading', percent: Math.round(p.percent || 0) })
  );
  autoUpdater.on('update-downloaded', (info) =>
    sendUpdateStatus({ status: 'downloaded', version: info.version })
  );
  autoUpdater.on('error', (err) =>
    sendUpdateStatus({ status: 'error', message: err?.message || 'Update check failed' })
  );

  setTimeout(() => {
    autoUpdater.checkForUpdates().catch(() => {});
  }, 4000);
}

function checkHealth() {
  return new Promise((resolve) => {
    const req = http.get('http://127.0.0.1:8787/health', { timeout: 1000 }, (res) => {
      res.resume();
      resolve(res.statusCode === 200);
    });
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

async function startBackend() {
  if (await checkHealth()) return;

  const backendDir =
    process.env.SIGNALORB_BACKEND_DIR ||
    (process.platform === 'win32'
      ? path.join(path.dirname(app.getPath('exe')), 'speech-models')
      : '/home/meg/speech-models');

  const pythonBin =
    process.platform === 'win32'
      ? path.join(backendDir, '.venv', 'Scripts', 'python.exe')
      : path.join(backendDir, '.venv', 'bin', 'python');

  const serverScript = path.join(backendDir, 'server.py');

  try {
    serverProc = spawn(pythonBin, [serverScript], {
      cwd: backendDir,
      detached: process.platform !== 'win32',
      stdio: 'ignore',
      env: {
        ...process.env,
        HF_HOME: process.env.HF_HOME || '/run/media/meg/A460501D604FF498/hf-models',
      },
    });
    serverOwned = true;
    serverProc.on('exit', () => {
      serverProc = null;
      serverOwned = false;
    });
  } catch (err) {
    console.error('Failed to start backend server:', err);
  }
}

function stopBackend() {
  if (!serverProc || !serverOwned) return;
  const pid = serverProc.pid;
  serverProc = null;
  serverOwned = false;
  if (!pid) return;

  try {
    if (process.platform === 'win32') {
      spawn('taskkill', ['/pid', String(pid), '/T', '/F'], { stdio: 'ignore' });
    } else {
      try {
        process.kill(-pid, 'SIGTERM');
      } catch {
        process.kill(pid, 'SIGTERM');
      }
      setTimeout(() => {
        try {
          process.kill(-pid, 'SIGKILL');
        } catch {
          // already exited
        }
      }, 1500);
    }
  } catch {
    // already exited
  }
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1180,
    height: 780,
    minWidth: 820,
    minHeight: 600,
    icon: path.join(__dirname, '../build/icon.png'),
    backgroundColor: '#07090f',
    titleBarStyle: process.platform === 'darwin' ? 'hiddenInset' : 'default',
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.cjs'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  if (process.env.VITE_DEV_SERVER_URL) {
    mainWindow.loadURL(process.env.VITE_DEV_SERVER_URL);
  } else {
    mainWindow.loadFile(path.join(__dirname, '../dist/index.html'));
  }
}

ipcMain.handle('check-for-updates', async () => {
  if (!app.isPackaged) {
    sendUpdateStatus({ status: 'up-to-date', version: app.getVersion() });
    return { ok: true, dev: true };
  }
  try {
    await autoUpdater.checkForUpdates();
    return { ok: true };
  } catch (err) {
    sendUpdateStatus({ status: 'error', message: err?.message || 'Update check failed' });
    return { ok: false, error: err?.message };
  }
});

ipcMain.handle('install-update', () => {
  stopBackend();
  autoUpdater.quitAndInstall(false, true);
});

app.whenReady().then(() => {
  startBackend();
  createWindow();
  setupAutoUpdater();
  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('before-quit', stopBackend);
app.on('will-quit', stopBackend);
app.on('window-all-closed', () => {
  stopBackend();
  if (process.platform !== 'darwin') app.quit();
});

process.on('SIGINT', () => {
  stopBackend();
  app.quit();
});
process.on('SIGTERM', () => {
  stopBackend();
  app.quit();
});
