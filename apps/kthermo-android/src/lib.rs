//! KThermo on Android: launches the KThermo wgpu + egui app inside `KThermoActivity`
//! and bridges the Android Storage Access Framework (SAF) file picker via JNI.
#![cfg(target_os = "android")]

use std::ffi::{c_void, CStr};
use std::path::PathBuf;
use std::ptr::null_mut;

use jni_sys::{jclass, jobject, jstring, JNIEnv, JavaVM, JNI_OK, JNI_VERSION_1_6};
use winit::event_loop::EventLoop;
use winit::platform::android::activity::AndroidApp;
use winit::platform::android::EventLoopBuilderExtAndroid;

#[no_mangle]
pub extern "system" fn Java_com_knoxxr_kthermo_KThermoActivity_nativeOnFilePicked(
    env: *mut JNIEnv,
    _cls: jclass,
    path: jstring,
) {
    if env.is_null() || path.is_null() {
        return;
    }
    unsafe {
        let get_utf = (**env).GetStringUTFChars;
        let rel_utf = (**env).ReleaseStringUTFChars;
        let (Some(get_fn), Some(rel_fn)) = (get_utf, rel_utf) else {
            return;
        };
        let ptr = get_fn(env, path, null_mut());
        if !ptr.is_null() {
            if let Ok(s) = CStr::from_ptr(ptr).to_str() {
                kthermo::android_bridge::push_picked_file(PathBuf::from(s));
            }
            rel_fn(env, path, ptr);
        }
    }
}

fn invoke_open_mesh_picker(android: &AndroidApp) {
    unsafe {
        let vm = android.vm_as_ptr() as *mut JavaVM;
        let activity = android.activity_as_ptr() as jobject;
        if vm.is_null() || activity.is_null() {
            return;
        }
        let mut env: *mut c_void = null_mut();
        let get_env = (**vm).GetEnv;
        let attach = (**vm).AttachCurrentThread;
        let detach = (**vm).DetachCurrentThread;
        let mut attached = false;
        let rc = get_env
            .map(|f| f(vm, &mut env, JNI_VERSION_1_6))
            .unwrap_or(-1);
        if rc != JNI_OK {
            if attach.map(|f| f(vm, &mut env, null_mut())).unwrap_or(-1) != JNI_OK {
                return;
            }
            attached = true;
        }
        let env = env as *mut JNIEnv;
        if !env.is_null() {
            if let (Some(get_cls), Some(get_mid), Some(call_void)) = (
                (**env).GetObjectClass,
                (**env).GetMethodID,
                (**env).CallVoidMethod,
            ) {
                let cls = get_cls(env, activity);
                if !cls.is_null() {
                    let mid = get_mid(env, cls, c"openMeshPicker".as_ptr(), c"()V".as_ptr());
                    if !mid.is_null() {
                        call_void(env, activity, mid);
                    }
                }
            }
            if let Some(exc_check) = (**env).ExceptionCheck {
                if exc_check(env) != 0 {
                    if let Some(exc_clear) = (**env).ExceptionClear {
                        exc_clear(env);
                    }
                }
            }
        }
        if attached {
            if let Some(detach_fn) = detach {
                let _ = detach_fn(vm);
            }
        }
    }
}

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

    let picker_app = android.clone();
    kthermo::android_bridge::register_open_picker(move || {
        invoke_open_mesh_picker(&picker_app);
    });

    let event_loop = EventLoop::builder()
        .with_android_app(android)
        .build()
        .expect("create Android event loop");
    let _ = kthermo::run_event_loop(event_loop);
}
