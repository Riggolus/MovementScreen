package com.movementscreen.app;

import android.os.Bundle;
import android.speech.tts.TextToSpeech;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.util.Locale;

/** Android's own voice for voice.js, because web pages inside an app can't speak. */
@CapacitorPlugin(name = "Voice")
public class VoicePlugin extends Plugin {

    private TextToSpeech tts;
    private boolean ready = false;
    /** Asked for while the voice was still starting. Only the newest is worth saying. */
    private String waiting = null;
    private float waitingVolume = 1f;
    /** Already started again for this text, so don't keep trying. */
    private boolean restarted = false;

    @Override
    public void load() {
        start();
    }

    private void start() {
        ready = false;
        tts = new TextToSpeech(getContext(), status -> {
            synchronized (this) {
                if (status != TextToSpeech.SUCCESS || tts == null) return;
                Locale own = Locale.getDefault();
                tts.setLanguage("en".equals(own.getLanguage()) ? own : Locale.US);
                ready = true;
                String text = waiting;
                waiting = null;
                if (text != null) sayNow(text, waitingVolume);
            }
        });
    }

    /** Says something now, replacing anything still being said. */
    @PluginMethod
    public synchronized void speak(PluginCall call) {
        String text = call.getString("text", "");
        float volume = call.getFloat("volume", 1f);
        restarted = false;
        if (ready) {
            sayNow(text, volume);
        } else {
            waiting = text;
            waitingVolume = volume;
        }
        call.resolve();
    }

    @PluginMethod
    public synchronized void stop(PluginCall call) {
        waiting = null;
        if (ready) tts.stop();
        call.resolve();
    }

    private void sayNow(String text, float volume) {
        Bundle how = new Bundle();
        how.putFloat(TextToSpeech.Engine.KEY_PARAM_VOLUME, volume);
        if (tts.speak(text, TextToSpeech.QUEUE_FLUSH, how, "voice") == TextToSpeech.SUCCESS || restarted) return;
        // Android can close the speech engine at any time. Start it again, and say this once it's back
        restarted = true;
        waiting = text;
        waitingVolume = volume;
        tts.shutdown();
        start();
    }

    @Override
    protected synchronized void handleOnDestroy() {
        ready = false;
        if (tts != null) tts.shutdown();
        tts = null;
    }
}
