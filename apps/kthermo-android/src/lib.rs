//! KThermo on Android: launches the KThermo wgpu + egui app inside `KThermoActivity`
//! and bridges the Android Storage Access Framework (SAF) file picker via JNI.
#![cfg(target_os = "android")]

use std::ffi::{c_void, CStr};
use std::path::PathBuf;
use std::ptr::null_mut;

use jni_sys::{
    jclass, jmethodID, jobject, jsize, jstring, jvalue, JNIEnv, JavaVM, JNI_OK, JNI_VERSION_1_6,
};
use winit::event_loop::EventLoop;
use winit::platform::android::activity::AndroidApp;
use winit::platform::android::EventLoopBuilderExtAndroid;

/// Calls a JNI function; evaluates to `None` in the surrounding function if the table lacks it.
macro_rules! jni {
    ($env:expr, $name:ident $(, $arg:expr)*) => {
        ((**$env).$name?)($env $(, $arg)*)
    };
}

/// Copies a Java string. Goes through UTF-16 because `GetStringUTFChars` returns "modified"
/// UTF-8, which is not valid UTF-8 as soon as the text contains an emoji.
unsafe fn string_from_java(env: *mut JNIEnv, s: jstring) -> Option<String> {
    if env.is_null() || s.is_null() {
        return None;
    }
    let len = jni!(env, GetStringLength, s);
    let mut units = vec![0u16; len.max(0) as usize];
    jni!(env, GetStringRegion, s, 0, len, units.as_mut_ptr());
    Some(String::from_utf16_lossy(&units))
}

unsafe fn string_to_java(env: *mut JNIEnv, s: &str) -> Option<jstring> {
    let units: Vec<u16> = s.encode_utf16().collect();
    let j = jni!(env, NewString, units.as_ptr(), units.len() as jsize);
    (!j.is_null()).then_some(j)
}

unsafe fn method(env: *mut JNIEnv, obj: jobject, name: &CStr, sig: &CStr) -> Option<jmethodID> {
    let cls = jni!(env, GetObjectClass, obj);
    if cls.is_null() {
        return None;
    }
    let mid = jni!(env, GetMethodID, cls, name.as_ptr(), sig.as_ptr());
    (!mid.is_null()).then_some(mid)
}

/// Clears a pending Java exception; `Some(())` if there was none.
unsafe fn no_exception(env: *mut JNIEnv) -> Option<()> {
    if jni!(env, ExceptionCheck) == 0 {
        return Some(());
    }
    jni!(env, ExceptionClear);
    None
}

/// Runs `f` with the JNI environment of this thread and the activity. The thread is attached if
/// necessary, local references are released and pending exceptions cleared afterwards.
fn with_activity<R>(
    android: &AndroidApp,
    f: impl FnOnce(*mut JNIEnv, jobject) -> Option<R>,
) -> Option<R> {
    let vm = android.vm_as_ptr() as *mut JavaVM;
    let activity = android.activity_as_ptr() as jobject;
    if vm.is_null() || activity.is_null() {
        return None;
    }
    unsafe {
        let detach = (**vm).DetachCurrentThread?;
        let mut env: *mut c_void = null_mut();
        let attached = ((**vm).GetEnv?)(vm, &mut env, JNI_VERSION_1_6) != JNI_OK;
        if attached && ((**vm).AttachCurrentThread?)(vm, &mut env, null_mut()) != JNI_OK {
            return None;
        }
        let out = in_local_frame(env as *mut JNIEnv, |env| f(env, activity));
        if attached {
            detach(vm);
        }
        out
    }
}

unsafe fn in_local_frame<R>(
    env: *mut JNIEnv,
    f: impl FnOnce(*mut JNIEnv) -> Option<R>,
) -> Option<R> {
    if env.is_null() {
        return None;
    }
    if jni!(env, PushLocalFrame, 16) != JNI_OK {
        no_exception(env);
        return None;
    }
    let out = f(env);
    no_exception(env);
    jni!(env, PopLocalFrame, null_mut());
    out
}

/// Calls a `String method(String…)` of the activity. `None` if it threw or returned null.
fn call_string(android: &AndroidApp, name: &CStr, sig: &CStr, args: &[&str]) -> Option<String> {
    with_activity(android, |env, activity| unsafe {
        let mid = method(env, activity, name, sig)?;
        let args = args
            .iter()
            .map(|a| string_to_java(env, a).map(|l| jvalue { l }))
            .collect::<Option<Vec<_>>>()?;
        let res = jni!(env, CallObjectMethodA, activity, mid, args.as_ptr());
        no_exception(env)?;
        string_from_java(env, res)
    })
}

/// Calls a `void method(String…)` of the activity.
fn call_void(android: &AndroidApp, name: &CStr, sig: &CStr, args: &[&str]) -> Option<()> {
    with_activity(android, |env, activity| unsafe {
        let mid = method(env, activity, name, sig)?;
        let args = args
            .iter()
            .map(|a| string_to_java(env, a).map(|l| jvalue { l }))
            .collect::<Option<Vec<_>>>()?;
        jni!(env, CallVoidMethodA, activity, mid, args.as_ptr());
        no_exception(env)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_knoxxr_kthermo_KThermoActivity_nativeOnFilePicked(
    env: *mut JNIEnv,
    _cls: jclass,
    path: jstring,
) {
    if let Some(p) = unsafe { string_from_java(env, path) } {
        kthermo::android_bridge::push_picked_file(PathBuf::from(p));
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

fn invoke_android_http_get(android: &AndroidApp, url: &str) -> Result<String, String> {
    call_string(
        android,
        c"httpGet",
        c"(Ljava/lang/String;)Ljava/lang/String;",
        &[url],
    )
    .ok_or_else(|| "Android HTTPS request failed".into())
}

fn invoke_android_install_apk(
    android: &AndroidApp,
    apk_url: &str,
    expected_sha256: Option<&str>,
) -> Result<(), String> {
    // Never hand an unverified download to the package installer.
    let Some(sha) = kthermo::android_bridge::valid_sha256(expected_sha256) else {
        return Err("이 릴리스에는 SHA-256 체크섬이 없어 앱 안에서 설치하지 않습니다. 릴리스 페이지에서 직접 받아 주세요. / This release has no SHA-256 checksum, so it is not installed from inside the app. Please download it from the release page.".into());
    };
    let reply = call_string(
        android,
        c"downloadAndInstallApk",
        c"(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;",
        &[apk_url, sha],
    );
    match reply.as_deref() {
        Some("") => Ok(()),
        Some("PERMISSION_REQUIRED") => Err(
            "Android '알 수 없는 앱 설치' 권한 화면을 열었습니다. 스위치를 켠 뒤 돌아오면 자동으로 업데이트가 이어집니다. / Allow installs from this source; the update continues when you return."
                .into(),
        ),
        Some(reason) => Err(reason.into()),
        None => Err("Android APK 설치 호출 실패 / Android APK install call failed".into()),
    }
}

fn pull_android_safe_insets(android: &AndroidApp) {
    let insets = with_activity(android, |env, activity| unsafe {
        let mid = method(env, activity, c"getSafeInsetsDp", c"()[F")?;
        let arr = jni!(env, CallObjectMethodA, activity, mid, std::ptr::null());
        no_exception(env)?;
        if arr.is_null() || jni!(env, GetArrayLength, arr) < 4 {
            return None;
        }
        let mut v = [0f32; 4];
        jni!(env, GetFloatArrayRegion, arr, 0, 4, v.as_mut_ptr());
        Some(v)
    });
    if let Some([top, bottom, left, right]) = insets {
        kthermo::android_bridge::set_safe_area_insets(top, bottom, left, right);
    }
}

extern "C" {
    fn _exit(status: std::ffi::c_int) -> !;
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
        call_void(&picker_app, c"openMeshPicker", c"()V", &[]);
    });

    let http_app = android.clone();
    kthermo::register_android_updater_hooks(move |url| invoke_android_http_get(&http_app, url), {
        let url_app = android.clone();
        move |url| {
            call_void(&url_app, c"openUrl", c"(Ljava/lang/String;)V", &[url])
                .ok_or_else(|| "Android openUrl failed".into())
        }
    });
    let apk_app = android.clone();
    kthermo::register_android_install_apk_hook(move |url, sha| {
        invoke_android_install_apk(&apk_app, url, sha)
    });

    let result = EventLoop::builder()
        .with_android_app(android.clone())
        .build()
        .map_err(anyhow::Error::from)
        .and_then(kthermo::run_event_loop);
    if let Err(e) = result {
        let msg = format!("KThermo: {e}");
        call_void(&android, c"showToast", c"(Ljava/lang/String;)V", &[&msg]);
        std::thread::sleep(std::time::Duration::from_secs(3));
    }
    // winit allows one event loop per process, but Android keeps the process after the activity is
    // destroyed and would start the next one in it. End it here; unsaved work is already flushed.
    // `_exit` skips C++ destructors that would race with the still running UI threads.
    unsafe { _exit(0) }
}
