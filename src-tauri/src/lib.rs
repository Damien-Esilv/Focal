use serde::Serialize;
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::{Emitter, Manager, RunEvent, WindowEvent};
use tauri_plugin_updater::UpdaterExt;

struct SidecarState(Mutex<Option<Child>>);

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

fn wait_for_server(port: u16, timeout: Duration) -> bool {
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let start = Instant::now();
    while start.elapsed() < timeout {
        if TcpStream::connect_timeout(&addr, Duration::from_millis(120)).is_ok() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(80));
    }
    false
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

fn spawn_sidecar_and_navigate(app: &tauri::AppHandle) -> Result<(), String> {
    terminate_sidecar(app);
    let bin = resolve_server_binary(app)?;
    let port = find_free_port();

    let mut cmd = Command::new(&bin);
    cmd.args(["--host", "127.0.0.1", "--port", &port.to_string(), "--headless"])
        .env("FOCAL_NO_AUTO_SHUTDOWN", "1")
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

    if let Some(state) = app.try_state::<SidecarState>() {
        if let Ok(mut guard) = state.0.lock() {
            *guard = Some(child);
        }
    }

    let handle = app.clone();
    std::thread::spawn(move || {
        if wait_for_server(port, Duration::from_secs(25)) {
            if let Some(win) = handle.get_webview_window("main") {
                if let Ok(url) = format!("http://127.0.0.1:{port}").parse() {
                    let _ = win.navigate(url);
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
            terminate_sidecar(app_handle);
            app_handle.exit(0);
        }
        RunEvent::ExitRequested { .. } | RunEvent::Exit => {
            terminate_sidecar(app_handle);
        }
        _ => {}
    });
}
