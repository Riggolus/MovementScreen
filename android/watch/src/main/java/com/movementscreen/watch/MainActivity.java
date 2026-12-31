package com.movementscreen.watch;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.widget.Button;
import android.widget.TextView;

/** One screen: heart rate, whether the phone is getting it, and Start or Stop. */
public class MainActivity extends Activity {

    private final Runnable show = this::show;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        setContentView(R.layout.main);
        findViewById(R.id.button).setOnClickListener(v -> {
            if (HeartService.state.running) stopService(new Intent(this, HeartService.class));
            else if (allowed()) start();
            else ask();
        });
    }

    private boolean allowed() {
        return checkSelfPermission(Manifest.permission.BODY_SENSORS) == PackageManager.PERMISSION_GRANTED;
    }

    private void ask() {
        // The notification only shows that it's running, so it works without that one
        requestPermissions(Build.VERSION.SDK_INT >= 33
            ? new String[] { Manifest.permission.BODY_SENSORS, Manifest.permission.POST_NOTIFICATIONS }
            : new String[] { Manifest.permission.BODY_SENSORS }, 1);
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] permissions, int[] results) {
        if (allowed()) start();
        else ((TextView) findViewById(R.id.message)).setText("Allow the heart rate sensor in the watch's Settings, under Apps");
    }

    private void start() {
        startForegroundService(new Intent(this, HeartService.class));
    }

    @Override
    protected void onResume() {
        super.onResume();
        HeartService.state.changed = show;
        show();
    }

    @Override
    protected void onPause() {
        HeartService.state.changed = null;
        super.onPause();
    }

    private void show() {
        HeartService.State s = HeartService.state;
        ((TextView) findViewById(R.id.number)).setText(s.running && s.bpm > 0 ? String.valueOf(s.bpm) : "--");
        ((Button) findViewById(R.id.button)).setText(s.running ? "Stop" : "Start");
        ((TextView) findViewById(R.id.message)).setText(
            s.problem != null ? s.problem
            : !s.running ? "Heart rate for your workout"
            : s.bpm <= 0 ? "Finding your pulse. Wear the watch snugly"
            : s.sending ? "Sending to your phone"
            : "Phone not found. Open the app on it");
    }
}
