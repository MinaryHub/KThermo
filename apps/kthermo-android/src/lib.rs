//! KThermo on Android: launches the KThermo wgpu + egui app inside a NativeActivity.
#![cfg(target_os = "android")]

use winit::event_loop::EventLoop;
use winit::platform::android::activity::AndroidApp;
use winit::platform::android::EventLoopBuilderExtAndroid;

#[no_mangle]
fn android_main(android: AndroidApp) {
    let internal = android.internal_data_path();
    let external = android.external_data_path();
    if let Some(home) = external.clone().or_else(|| internal.clone()) {
        std::env::set_var("HOME", &home);
        let _ = std::fs::create_dir_all(home.join("Documents"));
    }
    if let Some(dir) = internal.or(external) {
        std::env::set_var("XDG_CONFIG_HOME", dir.join("config"));
        std::env::set_var("XDG_CACHE_HOME", dir.join("cache"));
        std::env::set_var("XDG_DATA_HOME", dir.join("data"));
    }

    let event_loop = EventLoop::builder()
        .with_android_app(android)
        .build()
        .expect("create Android event loop");
    let _ = kthermo::run_event_loop(event_loop);
}
