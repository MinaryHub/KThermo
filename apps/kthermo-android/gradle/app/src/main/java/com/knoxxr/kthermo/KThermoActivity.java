package com.knoxxr.kthermo;

import android.app.Activity;
import android.app.NativeActivity;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.provider.OpenableColumns;
import android.view.View;
import android.view.WindowInsets;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;

/**
 * Thin NativeActivity subclass providing:
 * - Android Storage Access Framework (SAF) document picker for .stl/.obj CAD meshes
 * - Native Android TLS HTTPS GET for GitHub Releases update checks
 * - Browser / APK download intent launcher for Android updates
 * - System bar & display cutout safe-area insets bridge for mobile UI
 */
public class KThermoActivity extends NativeActivity {
    private static final int REQ_OPEN_MESH = 7301;

    private static native void nativeOnFilePicked(String cachedPath);
    private static native void nativeOnSafeInsets(float topDp, float bottomDp, float leftDp, float rightDp);

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        View decor = getWindow() != null ? getWindow().getDecorView() : null;
        if (decor != null) {
            decor.setOnApplyWindowInsetsListener((v, insets) -> {
                float density = Math.max(1.0f, getResources().getDisplayMetrics().density);
                float top;
                float bottom;
                float left;
                float right;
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
                try {
                    nativeOnSafeInsets(top, bottom, left, right);
                } catch (UnsatisfiedLinkError ignored) {
                }
                return v.onApplyWindowInsets(insets);
            });
            decor.requestApplyInsets();
        }
    }

    public void openMeshPicker() {
        runOnUiThread(() -> {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("*/*");
            startActivityForResult(intent, REQ_OPEN_MESH);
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

    public boolean openUrl(String urlStr) {
        try {
            runOnUiThread(() -> {
                try {
                    Intent intent = new Intent(Intent.ACTION_VIEW, Uri.parse(urlStr));
                    intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                    startActivity(intent);
                } catch (Exception ignored) {
                }
            });
            return true;
        } catch (Exception e) {
            return false;
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_OPEN_MESH && resultCode == Activity.RESULT_OK && data != null) {
            Uri uri = data.getData();
            if (uri != null) {
                String cached = copyUriToCache(uri);
                if (cached != null) {
                    nativeOnFilePicked(cached);
                }
            }
        }
    }

    private String copyUriToCache(Uri uri) {
        String name = "imported_mesh.stl";
        try (Cursor cursor = getContentResolver().query(uri, null, null, null, null)) {
            if (cursor != null && cursor.moveToFirst()) {
                int idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME);
                if (idx >= 0) {
                    String display = cursor.getString(idx);
                    if (display != null && !display.trim().isEmpty()) {
                        name = display.replaceAll("[^a-zA-Z0-9._-]", "_");
                    }
                }
            }
        } catch (Exception ignored) {
        }
        File outFile = new File(getCacheDir(), name);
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
