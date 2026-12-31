package com.movementscreen.app;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.provider.DocumentsContract;
import android.util.Base64;
import androidx.activity.result.ActivityResult;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.ActivityCallback;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;

/** Saves backups and exports for save_file.js, because web pages inside an app can't download. */
@CapacitorPlugin(name = "Files")
public class FilePlugin extends Plugin {

    /** Collects the pieces until the user has chosen where to save them. */
    private File waiting() {
        return new File(getContext().getCacheDir(), "saving.tmp");
    }

    @PluginMethod
    public void begin(PluginCall call) {
        write(call, new byte[0], false);
    }

    @PluginMethod
    public void add(PluginCall call) {
        write(call, Base64.decode(call.getString("data", ""), Base64.DEFAULT), true);
    }

    private void write(PluginCall call, byte[] bytes, boolean append) {
        try (OutputStream out = new FileOutputStream(waiting(), append)) {
            out.write(bytes);
        } catch (IOException e) {
            call.reject("The phone may be out of space.");
            return;
        }
        call.resolve();
    }

    /** Asks where to save it. Answers saved: false if they go back without choosing. */
    @PluginMethod
    public void save(PluginCall call) {
        Intent ask = new Intent(Intent.ACTION_CREATE_DOCUMENT)
            .addCategory(Intent.CATEGORY_OPENABLE)
            .setType(call.getString("type", "application/octet-stream"))
            .putExtra(Intent.EXTRA_TITLE, call.getString("name", "movementscreen"));
        startActivityForResult(call, ask, "chosen");
    }

    @ActivityCallback
    private void chosen(PluginCall call, ActivityResult result) {
        Uri place = result.getResultCode() == Activity.RESULT_OK && result.getData() != null ? result.getData().getData() : null;
        // The place can be a cloud drive, so don't hold up the screen
        new Thread(() -> {
            String problem = null;
            if (place != null) {
                try (InputStream in = new FileInputStream(waiting()); OutputStream out = getContext().getContentResolver().openOutputStream(place, "wt")) {
                    if (out == null) throw new IOException();
                    byte[] some = new byte[65536];
                    for (int n; (n = in.read(some)) > 0; ) out.write(some, 0, n);
                } catch (IOException | RuntimeException e) {
                    problem = "The file couldn't be saved there. Try another place.";
                    // Don't leave half a backup behind that looks like a whole one
                    try { DocumentsContract.deleteDocument(getContext().getContentResolver(), place); } catch (Exception ignored) {}
                }
            }
            waiting().delete();
            if (call == null) return;
            if (problem != null) call.reject(problem);
            else call.resolve(new JSObject().put("saved", place != null));
        }).start();
    }
}
