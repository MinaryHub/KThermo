package com.knoxxr.kthermo;

import android.app.Activity;
import android.app.NativeActivity;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.provider.OpenableColumns;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;

/**
 * Thin NativeActivity subclass providing Android Storage Access Framework (SAF)
 * document picker for importing .stl / .obj CAD meshes into KThermo without extra permissions.
 */
public class KThermoActivity extends NativeActivity {
    private static final int REQ_OPEN_MESH = 7301;

    private static native void nativeOnFilePicked(String cachedPath);

    public void openMeshPicker() {
        runOnUiThread(() -> {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            intent.setType("*/*");
            startActivityForResult(intent, REQ_OPEN_MESH);
        });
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
