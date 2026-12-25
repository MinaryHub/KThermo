package com.knoxxr.kthermo;

import android.app.Activity;
import android.app.NativeActivity;
import android.app.PendingIntent;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.pm.PackageInstaller;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.provider.Settings;
import android.util.Base64;
import android.view.View;
import android.view.WindowInsets;
import android.widget.Toast;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.util.Locale;

/**
 * Thin NativeActivity subclass providing:
 * - Android Storage Access Framework (SAF) document picker for .stl/.obj CAD meshes
 * - Native Android TLS HTTPS GET for GitHub Releases update checks
 * - Native Android in-place APK downloader, SHA-256 verifier, and PackageInstaller.Session updater
 * - Browser / APK download intent launcher fallback
 * - System bar & display cutout safe-area insets bridge for mobile UI
 */
public class KThermoActivity extends NativeActivity {
    private static final int REQ_OPEN_MESH = 7301;
    private static final String ACTION_INSTALL_RESULT = "com.knoxxr.kthermo.INSTALL_RESULT";
    private static final String PREFS_UPDATER = "kthermo_updater";
    private static final String KEY_TOKEN = "install_token";

    private volatile String pendingApkUrl = null;
    private volatile String pendingApkSha256 = null;
    private volatile boolean waitingForInstallPermission = false;
    private volatile float safeTopDp = 0f;
    private volatile float safeBottomDp = 0f;
    private volatile float safeLeftDp = 0f;
    private volatile float safeRightDp = 0f;

    static {
        try {
            System.loadLibrary("kthermo_android");
        } catch (Throwable ignored) {
        }
    }

    private static native void nativeOnFilePicked(String cachedPath);
    private static native void nativeOnSafeInsets(float topDp, float bottomDp, float leftDp, float rightDp);

    private static String tr(String ko, String en) {
        return "ko".equals(Locale.getDefault().getLanguage()) ? ko : en;
    }

    private float resourceDimenDp(String name) {
        int id = getResources().getIdentifier(name, "dimen", "android");
        if (id > 0) {
            float density = Math.max(1.0f, getResources().getDisplayMetrics().density);
            return getResources().getDimensionPixelSize(id) / density;
        }
        return 0f;
    }

    private void updateSafeInsets(WindowInsets insets) {
        float density = Math.max(1.0f, getResources().getDisplayMetrics().density);
        float top = 0f;
        float bottom = 0f;
        float left = 0f;
        float right = 0f;
        if (insets != null) {
            if (Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets sb = insets.getInsets(
                        WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
                top = sb.top / density;
                bottom = sb.bottom / density;
                left = sb.left / density;
                right = sb.right / density;
            } else {
                top = insets.getSystemWindowInsetTop() / density;
                bottom = insets.getSystemWindowInsetBottom() / density;
                left = insets.getSystemWindowInsetLeft() / density;
                right = insets.getSystemWindowInsetRight() / density;
            }
        }
        // Fallback for devices (e.g. Samsung One UI / Android 14-15) before first insets pass
        if (top < 1.0f) {
            top = Math.max(24.0f, resourceDimenDp("status_bar_height"));
        }
        safeTopDp = top;
        safeBottomDp = bottom;
        safeLeftDp = left;
        safeRightDp = right;
        try {
            nativeOnSafeInsets(top, bottom, left, right);
        } catch (UnsatisfiedLinkError ignored) {
        }
    }

    /** Called via JNI by Rust on startup so safe insets are guaranteed even if WindowInsets fired early. */
    public float[] getSafeInsetsDp() {
        if (safeTopDp < 1.0f) {
            View decor = getWindow() != null ? getWindow().getDecorView() : null;
            updateSafeInsets(decor != null ? decor.getRootWindowInsets() : null);
        }
        return new float[]{safeTopDp, safeBottomDp, safeLeftDp, safeRightDp};
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        if (getWindow() != null) {
            getWindow().setStatusBarColor(0xFF0F141F);
            getWindow().setNavigationBarColor(0xFF0E131E);
        }
        View decor = getWindow() != null ? getWindow().getDecorView() : null;
        if (decor != null) {
            decor.setOnApplyWindowInsetsListener((v, insets) -> {
                updateSafeInsets(insets);
                return v.onApplyWindowInsets(insets);
            });
            updateSafeInsets(decor.getRootWindowInsets());
            decor.requestApplyInsets();
        } else {
            updateSafeInsets(null);
        }
        handleInstallResultIntent(getIntent());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleInstallResultIntent(intent);
    }

    @Override
    public void onWindowFocusChanged(boolean hasFocus) {
        super.onWindowFocusChanged(hasFocus);
        if (hasFocus && getWindow() != null && getWindow().getDecorView() != null) {
            updateSafeInsets(getWindow().getDecorView().getRootWindowInsets());
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (getWindow() != null && getWindow().getDecorView() != null) {
            updateSafeInsets(getWindow().getDecorView().getRootWindowInsets());
            getWindow().getDecorView().requestApplyInsets();
        }
        if (waitingForInstallPermission && pendingApkUrl != null) {
            if (Build.VERSION.SDK_INT < 26 || getPackageManager().canRequestPackageInstalls()) {
                waitingForInstallPermission = false;
                final String url = pendingApkUrl;
                final String sha = pendingApkSha256;
                pendingApkUrl = null;
                pendingApkSha256 = null;
                new Thread(() -> {
                    // The Rust side already got its answer (PERMISSION_REQUIRED): report here.
                    String err = downloadAndInstallApk(url, sha);
                    if (!err.isEmpty() && !"PERMISSION_REQUIRED".equals(err)) {
                        showToast(err);
                    }
                }, "kthermo-apk-updater").start();
            }
        }
    }

    /** Also called via JNI. */
    public void showToast(final String msg) {
        runOnUiThread(() -> Toast.makeText(this, msg, Toast.LENGTH_LONG).show());
    }

    private void handleInstallResultIntent(Intent intent) {
        if (intent == null || !ACTION_INSTALL_RESULT.equals(intent.getAction())) {
            return;
        }
        // The activity is exported (launcher), so any app can send this action. Only the package
        // installer callback carries the token; otherwise the nested intent below would let
        // other apps start activities in our name.
        String expected = getSharedPreferences(PREFS_UPDATER, MODE_PRIVATE).getString(KEY_TOKEN, null);
        if (expected == null || !expected.equals(intent.getStringExtra(KEY_TOKEN))) {
            return;
        }
        int status = intent.getIntExtra(PackageInstaller.EXTRA_STATUS, PackageInstaller.STATUS_FAILURE);
        String msg = intent.getStringExtra(PackageInstaller.EXTRA_STATUS_MESSAGE);
        if (status != PackageInstaller.STATUS_PENDING_USER_ACTION) {
            // Final answer: the token has done its job (also stops repeats on re-creation).
            getSharedPreferences(PREFS_UPDATER, MODE_PRIVATE).edit().remove(KEY_TOKEN).apply();
        }
        if (status == PackageInstaller.STATUS_PENDING_USER_ACTION) {
            Intent confirm = intent.getParcelableExtra(Intent.EXTRA_INTENT);
            if (confirm != null) {
                confirm.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                try {
                    startActivity(confirm);
                } catch (Exception e) {
                    showToast(tr("설치 확인 창을 열 수 없습니다: ", "Cannot open the install dialog: ") + e.getMessage());
                }
            }
        } else if (status == PackageInstaller.STATUS_SUCCESS) {
            showToast(tr("KThermo 업데이트가 완료되었습니다", "KThermo was updated"));
        } else if (status == PackageInstaller.STATUS_FAILURE_CONFLICT
                || status == PackageInstaller.STATUS_FAILURE_INCOMPATIBLE) {
            showToast(tr("서명이 다른 구버전(v0.9.2 이하)이 설치되어 있어 덮어쓸 수 없습니다. 기존 앱을 1회 삭제 후 다시 설치해 주세요.",
                    "The installed version has a different signature (v0.9.2 or older). Uninstall it once, then install again."));
        } else if (status != PackageInstaller.STATUS_FAILURE_ABORTED) {
            showToast(tr("업데이트 설치 실패", "Update failed") + " (" + status + "): "
                    + (msg != null ? msg : tr("알 수 없는 오류", "unknown error")));
        }
    }

    public void openMeshPicker() {
        runOnUiThread(() -> {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("*/*");
            try {
                startActivityForResult(intent, REQ_OPEN_MESH);
            } catch (ActivityNotFoundException e) {
                showToast(tr("이 기기에는 파일 선택 앱이 없습니다.", "This device has no file picker."));
            }
        });
    }

    public String httpGet(String urlStr) {
        HttpURLConnection conn = null;
        try {
            URL url = new URL(urlStr);
            conn = (HttpURLConnection) url.openConnection();
            conn.setRequestMethod("GET");
            conn.setConnectTimeout(15000);
            conn.setReadTimeout(30000);
            conn.setInstanceFollowRedirects(true);
            conn.setRequestProperty("User-Agent", "KThermo-Android");
            conn.setRequestProperty("Accept", "application/vnd.github+json");
            int code = conn.getResponseCode();
            if (code < 200 || code >= 300) {
                return null;
            }
            StringBuilder sb = new StringBuilder();
            try (BufferedReader br = new BufferedReader(
                    new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8))) {
                char[] buf = new char[4096];
                int n;
                while ((n = br.read(buf)) > 0) {
                    sb.append(buf, 0, n);
                }
            }
            return sb.toString();
        } catch (Exception e) {
            return null;
        } finally {
            if (conn != null) {
                conn.disconnect();
            }
        }
    }

    /**
     * Downloads a signed KThermo release APK over HTTPS, verifies its SHA-256 (required),
     * and launches Android's native PackageInstaller in-place update session so an existing
     * installation is upgraded directly while preserving user data.
     *
     * Returns empty string "" on success (installer UI launched), or a user-facing error message.
     */
    public String downloadAndInstallApk(String apkUrl, String expectedSha256) {
        if (apkUrl == null || apkUrl.trim().isEmpty()) {
            return tr("APK 다운로드 URL이 비어 있습니다.", "The APK download URL is empty.");
        }
        if (expectedSha256 == null || !expectedSha256.trim().matches("[0-9a-fA-F]{64}")) {
            return tr("SHA-256 체크섬이 없어 설치하지 않습니다.", "Not installed: the SHA-256 checksum is missing.");
        }
        if (Build.VERSION.SDK_INT >= 26 && !getPackageManager().canRequestPackageInstalls()) {
            pendingApkUrl = apkUrl;
            pendingApkSha256 = expectedSha256;
            waitingForInstallPermission = true;
            showToast(tr("앱 내 바로 업데이트를 위해 '이 출처 허용'을 켜 주세요. 허용 후 자동으로 설치가 이어집니다.",
                    "Turn on 'Allow from this source' to update; the installation then continues."));
            runOnUiThread(() -> {
                try {
                    Intent perm = new Intent(
                            Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                            Uri.parse("package:" + getPackageName()));
                    perm.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    startActivity(perm);
                } catch (Exception ignored) {
                }
            });
            return "PERMISSION_REQUIRED";
        }

        File apkFile = new File(getCacheDir(), "kthermo-update.apk");
        HttpURLConnection conn = null;
        PackageInstaller pi = getPackageManager().getPackageInstaller();
        int openSessionId = -1;
        try {
            // Follow redirects manually (GitHub Releases redirects across hosts to CDN)
            String currentUrl = apkUrl;
            int redirects = 0;
            while (true) {
                if (conn != null) {
                    conn.disconnect();
                }
                URL url = new URL(currentUrl);
                if (!"https".equalsIgnoreCase(url.getProtocol())) {
                    return tr("안전하지 않은 다운로드 주소입니다: ", "Refused an insecure download address: ") + url.getHost();
                }
                conn = (HttpURLConnection) url.openConnection();
                conn.setRequestMethod("GET");
                conn.setConnectTimeout(20000);
                conn.setReadTimeout(60000);
                conn.setInstanceFollowRedirects(false);
                conn.setRequestProperty("User-Agent", "KThermo-Android");
                int code = conn.getResponseCode();
                if (code == HttpURLConnection.HTTP_MOVED_TEMP
                        || code == HttpURLConnection.HTTP_MOVED_PERM
                        || code == HttpURLConnection.HTTP_SEE_OTHER
                        || code == 307
                        || code == 308) {
                    String loc = conn.getHeaderField("Location");
                    if (loc == null || ++redirects > 8) {
                        return tr("다운로드 리다이렉트 오류", "Download redirect error") + " (HTTP " + code + ")";
                    }
                    currentUrl = new URL(new URL(currentUrl), loc).toString();
                    continue;
                }
                if (code < 200 || code >= 300) {
                    return tr("APK 다운로드 실패", "APK download failed") + " (HTTP " + code + ")";
                }
                break;
            }

            MessageDigest md = MessageDigest.getInstance("SHA-256");
            try (InputStream in = conn.getInputStream();
                 FileOutputStream out = new FileOutputStream(apkFile)) {
                byte[] buf = new byte[32768];
                int n;
                while ((n = in.read(buf)) > 0) {
                    out.write(buf, 0, n);
                    md.update(buf, 0, n);
                }
                out.flush();
            }

            StringBuilder hex = new StringBuilder(64);
            for (byte b : md.digest()) {
                hex.append(String.format(Locale.ROOT, "%02x", b & 0xff));
            }
            if (!hex.toString().equalsIgnoreCase(expectedSha256.trim())) {
                return tr("APK SHA-256 무결성 검증 불일치 (다운로드 파일이 손상되었습니다)",
                        "APK SHA-256 mismatch (the download is damaged)");
            }

            long apkLen = apkFile.length();
            if (apkLen < 1024 * 1024) {
                return tr("다운로드된 APK 크기가 비정상적입니다", "Unexpected APK size") + " (" + apkLen + " B)";
            }

            PackageInstaller.SessionParams params =
                    new PackageInstaller.SessionParams(PackageInstaller.SessionParams.MODE_FULL_INSTALL);
            params.setAppPackageName(getPackageName());
            params.setSize(apkLen);
            if (Build.VERSION.SDK_INT >= 31) {
                params.setRequireUserAction(PackageInstaller.SessionParams.USER_ACTION_REQUIRED);
            }

            int sessionId = pi.createSession(params);
            openSessionId = sessionId;
            try (PackageInstaller.Session session = pi.openSession(sessionId)) {
                try (InputStream in = new FileInputStream(apkFile);
                     OutputStream out = session.openWrite("kthermo_base.apk", 0, apkLen)) {
                    byte[] buf = new byte[65536];
                    int n;
                    while ((n = in.read(buf)) > 0) {
                        out.write(buf, 0, n);
                    }
                    session.fsync(out);
                }

                Intent callbackIntent = new Intent(this, KThermoActivity.class);
                callbackIntent.setAction(ACTION_INSTALL_RESULT);
                byte[] rnd = new byte[24];
                new SecureRandom().nextBytes(rnd);
                String token = Base64.encodeToString(rnd, Base64.NO_WRAP);
                getSharedPreferences(PREFS_UPDATER, MODE_PRIVATE).edit().putString(KEY_TOKEN, token).commit();
                callbackIntent.putExtra(KEY_TOKEN, token);
                int piFlags = PendingIntent.FLAG_UPDATE_CURRENT;
                if (Build.VERSION.SDK_INT >= 31) {
                    piFlags |= PendingIntent.FLAG_MUTABLE;
                }
                PendingIntent pendingIntent = PendingIntent.getActivity(
                        this,
                        sessionId,
                        callbackIntent,
                        piFlags);
                session.commit(pendingIntent.getIntentSender());
                openSessionId = -1;
            }
            return "";
        } catch (Exception e) {
            return tr("Android 인플레이스 업데이트 실패: ", "Android in-place update failed: ") + e.getMessage();
        } finally {
            if (openSessionId != -1) {
                // Uncommitted sessions keep their staged copy of the APK until abandoned.
                try {
                    pi.abandonSession(openSessionId);
                } catch (Exception ignored) {
                }
            }
            //noinspection ResultOfMethodCallIgnored
            apkFile.delete();
            if (conn != null) {
                conn.disconnect();
            }
        }
    }

    public void openUrl(String urlStr) {
        runOnUiThread(() -> {
            try {
                Intent intent = new Intent(Intent.ACTION_VIEW, Uri.parse(urlStr));
                intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                startActivity(intent);
            } catch (Exception e) {
                showToast(tr("브라우저를 열 수 없습니다.", "Cannot open the browser."));
            }
        });
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_OPEN_MESH && resultCode == Activity.RESULT_OK && data != null) {
            Uri uri = data.getData();
            if (uri != null) {
                // Cloud providers download on read, which must not block the UI thread.
                new Thread(() -> {
                    String cached = copyUriToCache(uri);
                    if (cached != null) {
                        nativeOnFilePicked(cached);
                    } else {
                        showToast(tr("파일을 읽을 수 없습니다.", "Cannot read the file."));
                    }
                }, "kthermo-import").start();
            }
        }
    }

    /** Keeps letters of any script (the name becomes the model title) but nothing path-like. */
    static String safeFileName(String display) {
        String name = display.trim().replaceAll("[^\\p{L}\\p{N}._-]", "_");
        if (name.startsWith(".")) {
            name = "_" + name;
        }
        // File systems allow 255 bytes, i.e. at least 60 characters; keep the extension.
        return name.length() > 60 ? name.substring(name.length() - 60) : name;
    }

    private String copyUriToCache(Uri uri) {
        String name = "imported_mesh.stl";
        try (Cursor cursor = getContentResolver().query(uri, null, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                int idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) {
                    String display = cursor.getString(idx);
                    if (display != null && !display.trim().isEmpty()) {
                        name = safeFileName(display);
                    }
                }
            }
        } catch (Exception ignored) {
        }
        File dir = new File(getCacheDir(), "imported");
        //noinspection ResultOfMethodCallIgnored
        dir.mkdirs();
        File outFile = new File(dir, name);
        try (InputStream in = getContentResolver().openInputStream(uri);
             FileOutputStream out = new FileOutputStream(outFile)) {
            if (in == null) {
                return null;
            }
            byte[] buf = new byte[16384];
            int n;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
            }
            out.flush();
            return outFile.getAbsolutePath();
        } catch (Exception e) {
            return null;
        }
    }
}
