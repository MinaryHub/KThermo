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

#[no_mangle]
pub extern "system" fn Java_com_knoxxr_kthermo_KThermoActivity_nativeOnSafeInsets(
    _env: *mut JNIEnv,
    _cls: jclass,
    top_dp: f32,
    bottom_dp: f32,
    left_dp: f32,
    right_dp: f32,
) {
    kthermo::android_bridge::set_safe_area_insets(top_dp, bottom_dp, left_dp, right_dp);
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

fn invoke_android_http_get(android: &AndroidApp, url: &str) -> Result<String, String> {
    let c_url = std::ffi::CString::new(url).map_err(|_| "invalid URL string".to_string())?;
    unsafe {
        let vm = android.vm_as_ptr() as *mut JavaVM;
        let activity = android.activity_as_ptr() as jobject;
        if vm.is_null() || activity.is_null() {
            return Err("Android VM unavailable".into());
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
                return Err("JNI attach failed".into());
            }
            attached = true;
        }
        let env = env as *mut JNIEnv;
        let mut out: Result<String, String> = Err("Android HTTPS request failed".into());
        if !env.is_null() {
            if let (
                Some(get_cls),
                Some(get_mid),
                Some(new_str),
                Some(call_obj),
                Some(get_utf),
                Some(rel_utf),
                Some(del_local),
            ) = (
                (**env).GetObjectClass,
                (**env).GetMethodID,
                (**env).NewStringUTF,
                (**env).CallObjectMethod,
                (**env).GetStringUTFChars,
                (**env).ReleaseStringUTFChars,
                (**env).DeleteLocalRef,
            ) {
                let cls = get_cls(env, activity);
                if !cls.is_null() {
                    let mid = get_mid(
                        env,
                        cls,
                        c"httpGet".as_ptr(),
                        c"(Ljava/lang/String;)Ljava/lang/String;".as_ptr(),
                    );
                    if !mid.is_null() {
                        let j_url = new_str(env, c_url.as_ptr());
                        if !j_url.is_null() {
                            let res_obj = call_obj(env, activity, mid, j_url);
                            del_local(env, j_url);
                            if !res_obj.is_null() {
                                let res_str = res_obj as jstring;
                                let ptr = get_utf(env, res_str, null_mut());
                                if !ptr.is_null() {
                                    if let Ok(s) = CStr::from_ptr(ptr).to_str() {
                                        out = Ok(s.to_string());
                                    }
                                    rel_utf(env, res_str, ptr);
                                }
                                del_local(env, res_obj);
                            }
                        }
                    }
                    del_local(env, cls);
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
        out
    }
}

fn invoke_android_open_url(android: &AndroidApp, url: &str) -> Result<(), String> {
    let c_url = std::ffi::CString::new(url).map_err(|_| "invalid URL string".to_string())?;
    unsafe {
        let vm = android.vm_as_ptr() as *mut JavaVM;
        let activity = android.activity_as_ptr() as jobject;
        if vm.is_null() || activity.is_null() {
            return Err("Android VM unavailable".into());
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
                return Err("JNI attach failed".into());
            }
            attached = true;
        }
        let env = env as *mut JNIEnv;
        let mut ok = false;
        if !env.is_null() {
            if let (Some(get_cls), Some(get_mid), Some(new_str), Some(call_bool), Some(del_local)) = (
                (**env).GetObjectClass,
                (**env).GetMethodID,
                (**env).NewStringUTF,
                (**env).CallBooleanMethod,
                (**env).DeleteLocalRef,
            ) {
                let cls = get_cls(env, activity);
                if !cls.is_null() {
                    let mid = get_mid(
                        env,
                        cls,
                        c"openUrl".as_ptr(),
                        c"(Ljava/lang/String;)Z".as_ptr(),
                    );
                    if !mid.is_null() {
                        let j_url = new_str(env, c_url.as_ptr());
                        if !j_url.is_null() {
                            ok = call_bool(env, activity, mid, j_url) != 0;
                            del_local(env, j_url);
                        }
                    }
                    del_local(env, cls);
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
        if ok {
            Ok(())
        } else {
            Err("Android openUrl failed".into())
        }
    }
}

fn invoke_android_install_apk(
    android: &AndroidApp,
    apk_url: &str,
    expected_sha256: Option<&str>,
) -> Result<(), String> {
    let c_url = std::ffi::CString::new(apk_url).map_err(|_| "invalid APK URL".to_string())?;
    let c_sha = std::ffi::CString::new(expected_sha256.unwrap_or(""))
        .map_err(|_| "invalid SHA-256 string".to_string())?;
    unsafe {
        let vm = android.vm_as_ptr() as *mut JavaVM;
        let activity = android.activity_as_ptr() as jobject;
        if vm.is_null() || activity.is_null() {
            return Err("Android VM unavailable".into());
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
                return Err("JNI attach failed".into());
            }
            attached = true;
        }
        let env = env as *mut JNIEnv;
        let mut out: Result<(), String> = Err("Android APK 설치 호출 실패".into());
        if !env.is_null() {
            if let (
                Some(get_cls),
                Some(get_mid),
                Some(new_str),
                Some(call_obj),
                Some(get_utf),
                Some(rel_utf),
                Some(del_local),
            ) = (
                (**env).GetObjectClass,
                (**env).GetMethodID,
                (**env).NewStringUTF,
                (**env).CallObjectMethod,
                (**env).GetStringUTFChars,
                (**env).ReleaseStringUTFChars,
                (**env).DeleteLocalRef,
            ) {
                let cls = get_cls(env, activity);
                if !cls.is_null() {
                    let mid = get_mid(
                        env,
                        cls,
                        c"downloadAndInstallApk".as_ptr(),
                        c"(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;".as_ptr(),
                    );
                    if !mid.is_null() {
                        let j_url = new_str(env, c_url.as_ptr());
                        let j_sha = new_str(env, c_sha.as_ptr());
                        if !j_url.is_null() && !j_sha.is_null() {
                            let res_obj = call_obj(env, activity, mid, j_url, j_sha);
                            if !res_obj.is_null() {
                                let res_str = res_obj as jstring;
                                let ptr = get_utf(env, res_str, null_mut());
                                if !ptr.is_null() {
                                    if let Ok(s) = CStr::from_ptr(ptr).to_str() {
                                        if s.is_empty() {
                                            out = Ok(());
                                        } else if s == "PERMISSION_REQUIRED" {
                                            out = Err(
                                                "Android '알 수 없는 앱 설치' 권한 화면을 열었습니다. 스위치를 켠 뒤 돌아오면 자동으로 업데이트가 이어집니다."
                                                    .into(),
                                            );
                                        } else {
                                            out = Err(s.to_string());
                                        }
                                    }
                                    rel_utf(env, res_str, ptr);
                                }
                                del_local(env, res_obj);
                            }
                        }
                        if !j_url.is_null() {
                            del_local(env, j_url);
                        }
                        if !j_sha.is_null() {
                            del_local(env, j_sha);
                        }
                    }
                    del_local(env, cls);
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
        out
    }
}

fn pull_android_safe_insets(android: &AndroidApp) {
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
            if let (
                Some(get_cls),
                Some(get_mid),
                Some(call_obj),
                Some(get_len),
                Some(get_elems),
                Some(rel_elems),
                Some(del_local),
            ) = (
                (**env).GetObjectClass,
                (**env).GetMethodID,
                (**env).CallObjectMethod,
                (**env).GetArrayLength,
                (**env).GetFloatArrayElements,
                (**env).ReleaseFloatArrayElements,
                (**env).DeleteLocalRef,
            ) {
                let cls = get_cls(env, activity);
                if !cls.is_null() {
                    let mid = get_mid(env, cls, c"getSafeInsetsDp".as_ptr(), c"()[F".as_ptr());
                    if !mid.is_null() {
                        let arr_obj = call_obj(env, activity, mid);
                        if !arr_obj.is_null() {
                            let arr = arr_obj as jni_sys::jfloatArray;
                            let len = get_len(env, arr);
                            if len >= 4 {
                                let ptr = get_elems(env, arr, null_mut());
                                if !ptr.is_null() {
                                    let vals = std::slice::from_raw_parts(ptr, 4);
                                    kthermo::android_bridge::set_safe_area_insets(
                                        vals[0], vals[1], vals[2], vals[3],
                                    );
                                    rel_elems(env, arr, ptr, jni_sys::JNI_ABORT);
                                }
                            }
                            del_local(env, arr_obj);
                        }
                    }
                    del_local(env, cls);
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

    pull_android_safe_insets(&android);

    let picker_app = android.clone();
    kthermo::android_bridge::register_open_picker(move || {
        invoke_open_mesh_picker(&picker_app);
    });

    let http_app = android.clone();
    kthermo::register_android_updater_hooks(move |url| invoke_android_http_get(&http_app, url), {
        let url_app = android.clone();
        move |url| invoke_android_open_url(&url_app, url)
    });
    let apk_app = android.clone();
    kthermo::register_android_install_apk_hook(move |url, sha| {
        invoke_android_install_apk(&apk_app, url, sha)
    });

    let event_loop = EventLoop::builder()
        .with_android_app(android)
        .build()
        .expect("create Android event loop");
    let _ = kthermo::run_event_loop(event_loop);
}
