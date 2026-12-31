package com.movementscreen.app;

import android.os.Bundle;
import android.view.WindowManager;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {

    @Override
    public void onCreate(Bundle savedInstanceState) {
        registerPlugin(VoicePlugin.class);
        registerPlugin(FilePlugin.class);
        registerPlugin(WatchPlugin.class);
        super.onCreate(savedInstanceState);
        // The phone stands across the room during a set, so nobody touches it to keep it awake
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }
}
