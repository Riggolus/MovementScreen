package com.movementscreen.app;

import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.annotation.CapacitorPlugin;
import com.google.android.gms.wearable.MessageClient;
import com.google.android.gms.wearable.MessageEvent;
import com.google.android.gms.wearable.Wearable;
import java.nio.charset.StandardCharsets;
import org.json.JSONException;

/**
 * Passes heart rate from our watch app to heart.js. Android only delivers messages from an
 * app with the same ID and signing key, so no other app can send any.
 */
@CapacitorPlugin(name = "Watch")
public class WatchPlugin extends Plugin implements MessageClient.OnMessageReceivedListener {

    /** Same as in HeartService.java of the watch app. */
    private static final String PATH = "/heart";

    @Override
    public void load() {
        // On a phone without Google's services this fails quietly, and there is no watch
        Wearable.getMessageClient(getContext()).addListener(this);
    }

    @Override
    public void onMessageReceived(MessageEvent message) {
        if (!PATH.equals(message.getPath())) return;
        try {
            notifyListeners("heart", new JSObject(new String(message.getData(), StandardCharsets.UTF_8)));
        } catch (JSONException ignored) {
            // Not from a version of the watch app this one knows
        }
    }

    @Override
    protected void handleOnDestroy() {
        Wearable.getMessageClient(getContext()).removeListener(this);
    }
}
