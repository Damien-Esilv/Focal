use serde::Serialize;
use std::io::Write;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::{Emitter, Manager, RunEvent, WindowEvent};
use tauri_plugin_updater::UpdaterExt;

struct SidecarState(Mutex<Option<Child>>);

/// Port of the running server, to ask it to stop
static SERVER_PORT: AtomicU16 = AtomicU16::new(0);

#[derive(Clone, Serialize)]
struct UpdateProgressPayload {
    percent: f64,
    downloaded: usize,
    total: Option<u64>,
}

fn find_free_port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .ok()
        .and_then(|l| l.local_addr().ok())
        .map(|a| a.port())
        .unwrap_or(8765)
}

enum ServerWaitOutcome {
    Ready,
    ExitedEarly,
    /// The server explained why it cannot run on this computer: starting it again would not help
    CannotRun,
    TimedOut,
}

fn wait_for_server(app: &tauri::AppHandle, port: u16, timeout: Duration) -> ServerWaitOutcome {
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let start = Instant::now();
    let mut notified_slow = false;
    while start.elapsed() < timeout {
        if TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok() {
            return ServerWaitOutcome::Ready;
        }
        if !notified_slow && start.elapsed() >= Duration::from_secs(10) {
            notified_slow = true;
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.eval("window.__focalSplashSlow && window.__focalSplashSlow();");
            }
        }
        if let Some(state) = app.try_state::<SidecarState>() {
            if let Ok(mut guard) = state.0.lock() {
                if let Some(child) = guard.as_mut() {
                    if let Ok(Some(status)) = child.try_wait() {
                        *guard = None;
                        if status.code() == Some(78) {
                            return ServerWaitOutcome::CannotRun;
                        }
                        return ServerWaitOutcome::ExitedEarly;
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    ServerWaitOutcome::TimedOut
}

fn resolve_server_binary(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    let exe_name = if cfg!(windows) {
        "focal-server.exe"
    } else {
        "focal-server"
    };
    let res_dir = app
        .path()
        .resource_dir()
        .map_err(|e| format!("Failed to resolve resource dir: {e}"))?;
    let primary = res_dir.join("focal-server").join(exe_name);
    if primary.exists() {
        return Ok(primary);
    }
    let dev_fallback = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("resources")
        .join("focal-server")
        .join(exe_name);
    if dev_fallback.exists() {
        return Ok(dev_fallback);
    }
    Err(format!(
        "focal-server binary not found in {} or {}",
        primary.display(),
        dev_fallback.display()
    ))
}

#[tauri::command]
async fn install_app_update(app: tauri::AppHandle) -> Result<(), String> {
    let updater = app.updater().map_err(|e| e.to_string())?;
    let Some(update) = updater.check().await.map_err(|e| e.to_string())? else {
        return Err("No update available.".into());
    };

    let mut downloaded: usize = 0;
    let app_for_progress = app.clone();
    let app_for_finish = app.clone();
    update
        .download_and_install(
            move |chunk_len, content_len| {
                downloaded += chunk_len;
                let percent = match content_len {
                    Some(total) if total > 0 => ((downloaded as f64 / total as f64) * 100.0).min(100.0),
                    _ => 0.0,
                };
                let _ = app_for_progress.emit(
                    "focal-update-progress",
                    UpdateProgressPayload {
                        percent,
                        downloaded,
                        total: content_len,
                    },
                );
            },
            move || {
                terminate_sidecar(&app_for_finish);
            },
        )
        .await
        .map_err(|e| e.to_string())?;

    terminate_sidecar(&app);
    app.restart();
}

fn terminate_sidecar(app: &tauri::AppHandle) {
    if let Some(state) = app.try_state::<SidecarState>() {
        if let Ok(mut guard) = state.0.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

/// The user closes Focal: let the server clear the cache if the settings say so, then stop.
/// Killing it, as an update does, leaves the cache in place.
fn stop_sidecar_and_clear_cache(app: &tauri::AppHandle) {
    let Some(state) = app.try_state::<SidecarState>() else { return };
    // Taken out of the state first, otherwise keep_server_alive would start it again
    let Some(mut child) = state.0.lock().ok().and_then(|mut guard| guard.take()) else { return };
    let port = SERVER_PORT.load(Ordering::Relaxed);
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let asked = TcpStream::connect_timeout(&addr, Duration::from_millis(500)).and_then(|mut stream| {
        write!(stream, "POST /api/shutdown HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")?;
        // Closing without reading the answer could cancel the request
        stream.set_read_timeout(Some(Duration::from_secs(2)))?;
        std::io::Read::read(&mut stream, &mut [0u8; 256])
    });
    if asked.is_ok() {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(20) {
            if !matches!(child.try_wait(), Ok(None)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn spawn_sidecar_process(app: &tauri::AppHandle, port: u16) -> Result<(), String> {
    terminate_sidecar(app);
    let bin = resolve_server_binary(app)?;

    let mut cmd = Command::new(&bin);
    cmd.args(["--host", "127.0.0.1", "--port", &port.to_string(), "--headless"])
        .env("FOCAL_NO_AUTO_SHUTDOWN", "1")
        .env("FOCAL_PARENT_PID", std::process::id().to_string())
        .env("PYTHONUTF8", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());

    if let Ok(app_data_dir) = app.path().app_data_dir() {
        let _ = std::fs::create_dir_all(&app_data_dir);
        cmd.env("FOCAL_DATA_DIR", app_data_dir);
    }

    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn focal-server ({}): {e}", bin.display()))?;

    SERVER_PORT.store(port, Ordering::Relaxed);
    if let Some(state) = app.try_state::<SidecarState>() {
        if let Ok(mut guard) = state.0.lock() {
            *guard = Some(child);
        }
    }
    Ok(())
}

/// Restart the server if it dies while Focal is open (e.g. killed by a faulty graphics driver): the window
/// would stay open but dead. At most 3 times in 10 minutes. Returns once the server is stopped on purpose.
fn keep_server_alive(app: &tauri::AppHandle) {
    static RESTARTS: Mutex<Vec<Instant>> = Mutex::new(Vec::new());
    let current_pid = |app: &tauri::AppHandle| -> Option<u32> {
        let state = app.try_state::<SidecarState>()?;
        let guard = state.0.lock().ok()?;
        guard.as_ref().map(|child| child.id())
    };
    let Some(watched) = current_pid(app) else { return };
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let Some(state) = app.try_state::<SidecarState>() else { return };
        {
            let Ok(mut guard) = state.0.lock() else { return };
            match guard.as_mut() {
                Some(child) if child.id() == watched => match child.try_wait() {
                    Ok(Some(_status)) => *guard = None,
                    _ => continue,
                },
                _ => return, // stopped or replaced by Focal itself
            }
        }
        if let Ok(mut restarts) = RESTARTS.lock() {
            restarts.retain(|at| at.elapsed() < Duration::from_secs(600));
            if restarts.len() >= 3 {
                return;
            }
            restarts.push(Instant::now());
        }
        let _ = spawn_sidecar_and_navigate(app);
        return;
    }
}

fn spawn_sidecar_and_navigate(app: &tauri::AppHandle) -> Result<(), String> {
    let port = find_free_port();
    spawn_sidecar_process(app, port)?;

    let handle = app.clone();
    std::thread::spawn(move || {
        // The first start on Windows took 46 s on a GitHub machine: giving up early would show an error on a slow
        // PC while the server is still starting. A server that exits is noticed at once, and restarted once.
        match wait_for_server(&handle, port, Duration::from_secs(300)) {
            ServerWaitOutcome::Ready => {
                if let Some(win) = handle.get_webview_window("main") {
                    if let Ok(url) = format!("http://127.0.0.1:{port}").parse() {
                        let _ = win.navigate(url);
                    }
                }
                keep_server_alive(&handle);
            }
            ServerWaitOutcome::ExitedEarly => {
                std::thread::sleep(Duration::from_millis(600));
                let retry_port = find_free_port();
                if spawn_sidecar_process(&handle, retry_port).is_ok()
                    && matches!(
                        wait_for_server(&handle, retry_port, Duration::from_secs(300)),
                        ServerWaitOutcome::Ready
                    )
                {
                    if let Some(win) = handle.get_webview_window("main") {
                        if let Ok(url) = format!("http://127.0.0.1:{retry_port}").parse() {
                            let _ = win.navigate(url);
                        }
                    }
                    keep_server_alive(&handle);
                    return;
                }
                if let Some(win) = handle.get_webview_window("main") {
                    let _ = win.eval("window.__focalSplashError && window.__focalSplashError();");
                }
            }
            ServerWaitOutcome::CannotRun | ServerWaitOutcome::TimedOut => {
                if let Some(win) = handle.get_webview_window("main") {
                    let _ = win.eval("window.__focalSplashError && window.__focalSplashError();");
                }
            }
        }
    });
    Ok(())
}

#[tauri::command]
async fn restart_local_server(app: tauri::AppHandle) -> Result<(), String> {
    spawn_sidecar_and_navigate(&app)
}

#[tauri::command]
fn open_folder_native(path: String) -> Result<(), String> {
    let target = std::path::Path::new(&path);
    if !target.exists() || !target.is_dir() {
        return Err(format!("Folder not found: {path}"));
    }
    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(&path)
            .spawn()
            .map_err(|e| format!("Failed to open Finder: {e}"))?;
    }
    #[cfg(windows)]
    {
        Command::new("explorer.exe")
            .arg(&path)
            .spawn()
            .map_err(|e| format!("Failed to open Explorer: {e}"))?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(&path)
            .spawn()
            .map_err(|e| format!("Failed to open file manager: {e}"))?;
    }
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .manage(SidecarState(Mutex::new(None)))
        .invoke_handler(tauri::generate_handler![install_app_update, restart_local_server, open_folder_native])
        .setup(|app| {
            spawn_sidecar_and_navigate(app.handle())
                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Focal desktop application");

    app.run(|app_handle, event| match event {
        RunEvent::WindowEvent {
            event: WindowEvent::CloseRequested { .. } | WindowEvent::Destroyed,
            ..
        } => {
            if let Some(win) = app_handle.get_webview_window("main") {
                let _ = win.hide(); // clearing a large cache takes a few seconds
            }
            stop_sidecar_and_clear_cache(app_handle);
            app_handle.exit(0);
        }
        RunEvent::ExitRequested { .. } | RunEvent::Exit => {
            stop_sidecar_and_clear_cache(app_handle);
        }
        _ => {}
    });
}
