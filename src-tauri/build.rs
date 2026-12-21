fn main() {
    let attributes = tauri_build::Attributes::new().app_manifest(
        tauri_build::AppManifest::new()
            .commands(&["install_app_update", "restart_local_server", "open_folder_native"]),
    );
    tauri_build::try_build(attributes).expect("failed to run tauri-build");
}
