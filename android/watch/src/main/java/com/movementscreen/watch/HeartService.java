package com.movementscreen.watch;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.os.Build;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;
import com.google.android.gms.wearable.Node;
import com.google.android.gms.wearable.Wearable;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Reads the heart sensor and sends it to the phone each second, also with the watch's
 * screen off. What the phone hasn't received is kept and sent again.
 */
public class HeartService extends Service implements SensorEventListener {

    /** What the screen shows. Only used on the main thread. */
    static class State {
        boolean running, sending;
        int bpm;
        String problem;
        Runnable changed;
    }
    static final State state = new State();

    /** Same as in WatchPlugin.java of the phone app. */
    private static final String PATH = "/heart";
    private static final int SEND_MS = 1000, FIND_MS = 10000, MOST_AT_ONCE = 600, MOST_KEPT = 3600;
    private static final long FORGOTTEN_MS = 3 * 60 * 60 * 1000L;

    private final Handler main = new Handler(Looper.getMainLooper());
    private final List<String> unsent = new ArrayList<>();
    private PowerManager.WakeLock awake;
    private String phone = null;
    private boolean busy = false;
    private long startedAt, lookedAt = 0;

    @Override
    public int onStartCommand(Intent intent, int flags, int id) {
        if (state.running) return START_NOT_STICKY;
        NotificationManager notes = getSystemService(NotificationManager.class);
        notes.createNotificationChannel(new NotificationChannel("heart", "Heart rate", NotificationManager.IMPORTANCE_LOW));
        Notification note = new Notification.Builder(this, "heart")
            .setSmallIcon(R.drawable.ic_heart)
            .setContentTitle("Reading your heart rate")
            .setContentIntent(PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class), PendingIntent.FLAG_IMMUTABLE))
            .setOngoing(true)
            .build();
        if (Build.VERSION.SDK_INT >= 34) startForeground(1, note, ServiceInfo.FOREGROUND_SERVICE_TYPE_HEALTH);
        else startForeground(1, note);

        SensorManager sensors = getSystemService(SensorManager.class);
        Sensor heart = sensors.getDefaultSensor(Sensor.TYPE_HEART_RATE);
        if (heart == null || !sensors.registerListener(this, heart, SensorManager.SENSOR_DELAY_NORMAL)) {
            state.problem = "The heart rate sensor can't be used";
            changed();
            stopSelf();
            return START_NOT_STICKY;
        }
        awake = getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "movementscreen:heart");
        awake.acquire(FORGOTTEN_MS);
        startedAt = SystemClock.elapsedRealtime();
        state.running = true;
        state.problem = null;
        state.bpm = 0;
        state.sending = false;
        changed();
        main.post(tick);
        return START_NOT_STICKY;
    }

    @Override
    public void onSensorChanged(SensorEvent e) {
        long time = System.currentTimeMillis() - (SystemClock.elapsedRealtimeNanos() - e.timestamp) / 1000000;
        // The phone decides what to trust, so it gets the weak ones too
        unsent.add(String.format(Locale.US, "[%d,%d,%d]", time, Math.round(e.values[0]), e.accuracy));
        if (unsent.size() > MOST_KEPT) unsent.remove(0);
        state.bpm = e.accuracy > 0 ? Math.round(e.values[0]) : 0;
        changed();
    }

    @Override
    public void onAccuracyChanged(Sensor sensor, int accuracy) {}

    private final Runnable tick = new Runnable() {
        @Override
        public void run() {
            if (SystemClock.elapsedRealtime() - startedAt > FORGOTTEN_MS) {
                stopSelf();
                return;
            }
            main.postDelayed(this, SEND_MS);
            if (phone == null) find();
            else if (!busy && !unsent.isEmpty()) send();
        }
    };

    private void find() {
        long now = SystemClock.elapsedRealtime();
        if (lookedAt != 0 && now - lookedAt < FIND_MS) return;
        lookedAt = now;
        Wearable.getNodeClient(this).getConnectedNodes().addOnSuccessListener(nodes -> {
            for (Node node : nodes) if (phone == null || node.isNearby()) phone = node.getId();
        });
    }

    private void send() {
        List<String> batch = new ArrayList<>(unsent.subList(0, Math.min(MOST_AT_ONCE, unsent.size())));
        String message = "{\"now\":" + System.currentTimeMillis() + ",\"s\":[" + String.join(",", batch) + "]}";
        busy = true;
        Wearable.getMessageClient(this).sendMessage(phone, PATH, message.getBytes(StandardCharsets.UTF_8)).addOnCompleteListener(done -> {
            busy = false;
            state.sending = done.isSuccessful();
            if (state.sending) unsent.removeAll(batch);
            else phone = null; // look for it again
            changed();
        });
    }

    private static void changed() {
        if (state.changed != null) state.changed.run();
    }

    @Override
    public void onDestroy() {
        main.removeCallbacksAndMessages(null);
        getSystemService(SensorManager.class).unregisterListener(this);
        if (awake != null && awake.isHeld()) awake.release();
        state.running = false;
        state.bpm = 0;
        changed();
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
