package com.atanova.childguard

import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent

class BootReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent?) {
        if (intent?.action != Intent.ACTION_BOOT_COMPLETED) return
        val prefs = context.getSharedPreferences("monitor", Context.MODE_PRIVATE)
        if (prefs.getBoolean("child_mode", false)) {
            // Camera access cannot be started safely from this background boot receiver.
            // Ask the user to open the app and start the camera foreground service visibly.
            MonitorNotification.showBootReminder(context)
        }
    }
}