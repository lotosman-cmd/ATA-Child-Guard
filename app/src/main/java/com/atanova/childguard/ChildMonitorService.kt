package com.atanova.childguard

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.admin.DevicePolicyManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.BroadcastReceiver
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.Build
import android.os.SystemClock
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleService
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class ChildMonitorService : LifecycleService() {
    companion object {
        const val ACTION_START = "com.atanova.childguard.action.START_MONITOR"
        const val ACTION_STOP = "com.atanova.childguard.action.STOP_MONITOR"
        private const val NOTIFICATION_ID = 1201
    }

    private lateinit var detector: FaceDetector
    private lateinit var engine: FaceEmbeddingEngine
    private lateinit var worker: ExecutorService
    private var provider: ProcessCameraProvider? = null
    private var frameBusy = false
    private var embeddings: List<FloatArray> = emptyList()
    private var blinkClosedSeen = false
    private var blinkChallengeDone = false
    private var startedAt = 0L
    private var lockedOnce = false
    private var receiverRegistered = false
    private var lastStatusUpdate = 0L
    @Volatile private var serviceAlive = false

    private val screenReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            when (intent?.action) {
                Intent.ACTION_SCREEN_OFF -> stopCamera()
                Intent.ACTION_SCREEN_ON -> startCamera()
            }
        }
    }

    override fun onCreate() {
        super.onCreate()
        serviceAlive = true
        worker = Executors.newSingleThreadExecutor()
        engine = FaceEmbeddingEngine(this)
        detector = FaceDetection.getClient(
            FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                .build()
        )
        MonitorNotification.createChannel(this)
        val filter = IntentFilter().apply {
            addAction(Intent.ACTION_SCREEN_OFF)
            addAction(Intent.ACTION_SCREEN_ON)
        }
        ContextCompat.registerReceiver(this, screenReceiver, filter, ContextCompat.RECEIVER_NOT_EXPORTED)
        receiverRegistered = true
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        super.onStartCommand(intent, flags, startId)
        if (intent?.action == ACTION_STOP) {
            getSharedPreferences("monitor", MODE_PRIVATE).edit().putBoolean("child_mode", false).apply()
            stopSelf()
            return START_NOT_STICKY
        }
        val notification = MonitorNotification.buildServiceNotification(this, "پایش چهره کودک فعال است")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(NOTIFICATION_ID, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA)
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
        if (ContextCompat.checkSelfPermission(this, android.Manifest.permission.CAMERA) != android.content.pm.PackageManager.PERMISSION_GRANTED) {
            publishStatus("مجوز دوربین در دسترس نیست")
            stopSelf()
            return START_NOT_STICKY
        }
        embeddings = try {
            ChildProfileStore(this).loadAll().map { bytesToFloats(it) }
        } catch (_: Exception) { emptyList() }
        if (embeddings.isEmpty()) {
            publishStatus("ابتدا عکس مرجع کودک را در برنامه ثبت کنید")
            stopSelf()
            return START_NOT_STICKY
        }
        startCamera()
        return START_STICKY
    }

    private fun startCamera() {
        if (!serviceAlive || !getSharedPreferences("monitor", MODE_PRIVATE).getBoolean("child_mode", true)) return
        if (ContextCompat.checkSelfPermission(this, android.Manifest.permission.CAMERA) != android.content.pm.PackageManager.PERMISSION_GRANTED) return
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            if (!serviceAlive || !getSharedPreferences("monitor", MODE_PRIVATE).getBoolean("child_mode", true)) return@addListener
            try {
                val cameraProvider = future.get()
                provider = cameraProvider
                val analysis = ImageAnalysis.Builder()
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                analysis.setAnalyzer(worker) { proxy -> analyzeFrame(proxy) }
                cameraProvider.unbindAll()
                cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, analysis)
                publishStatus("دوربین پایش فعال است؛ حالت کودک")
            } catch (_: SecurityException) {
                publishStatus("اندروید اجازه دسترسی پس‌زمینه به دوربین را نداد")
                stopCamera()
            } catch (_: Exception) {
                publishStatus("راه‌اندازی دوربین ناموفق بود")
                stopCamera()
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun stopCamera() {
        try { provider?.unbindAll() } catch (_: Exception) {}
        provider = null
        frameBusy = false
        startedAt = 0L
        blinkClosedSeen = false
        blinkChallengeDone = false
    }

    private fun analyzeFrame(proxy: ImageProxy) {
        if (!serviceAlive || frameBusy || lockedOnce) {
            proxy.close()
            return
        }
        frameBusy = true
        val bitmap = imageProxyToBitmap(proxy)
        proxy.close()
        if (bitmap == null) {
            frameBusy = false
            return
        }
        detector.process(InputImage.fromBitmap(bitmap, 0))
            .addOnSuccessListener(worker) { faces ->
                try {
                    if (!serviceAlive || lockedOnce) return@addOnSuccessListener
                    val matched = if (faces.size == 1) {
                        val live = engine.embed(bitmap, faces[0])
                        live != null && embeddings.any { engine.cosineSimilarity(live, it) >= 0.34f }
                    } else false

                    if (!matched) {
                        startedAt = 0L
                        blinkClosedSeen = false
                        blinkChallengeDone = false
                        publishStatus("چهره تطبیق ندارد؛ شمارش صفر شد")
                        return@addOnSuccessListener
                    }

                    val face = faces[0]
                    if (!blinkChallengeDone) {
                        val left = face.leftEyeOpenProbability
                        val right = face.rightEyeOpenProbability
                        if (left != null && right != null) {
                            if (left < 0.25f && right < 0.25f) blinkClosedSeen = true
                            if (blinkClosedSeen && left > 0.65f && right > 0.65f) blinkChallengeDone = true
                        }
                    }
                    if (!blinkChallengeDone) {
                        startedAt = 0L
                        publishStatus("چهره تطبیق دارد؛ یک بار پلک بزنید")
                        return@addOnSuccessListener
                    }
                    if (startedAt == 0L) startedAt = SystemClock.elapsedRealtime()
                    val elapsed = (SystemClock.elapsedRealtime() - startedAt) / 1000L
                    val remaining = (10L - elapsed).coerceAtLeast(0L)
                    publishStatus("چهره کودک تطبیق دارد؛ قفل در ${remaining} ثانیه")
                    if (remaining == 0L) {
                        lockedOnce = true
                        val dpm = getSystemService(Context.DEVICE_POLICY_SERVICE) as DevicePolicyManager
                        val admin = ComponentName(this, ChildAdminReceiver::class.java)
                        if (dpm.isAdminActive(admin)) {
                            publishStatus("۱۰ ثانیه کامل شد؛ صفحه قفل شد")
                            dpm.lockNow()
                        } else {
                            publishStatus("۱۰ ثانیه کامل شد؛ مجوز مدیر دستگاه فعال نیست")
                        }
                    }
                } finally {
                    if (!bitmap.isRecycled) bitmap.recycle()
                    frameBusy = false
                }
            }
            .addOnFailureListener(worker) {
                if (!bitmap.isRecycled) bitmap.recycle()
                startedAt = 0L
                frameBusy = false
                publishStatus("خطا در تحلیل چهره")
            }
    }

    private fun publishStatus(message: String, force: Boolean = false) {
        val now = SystemClock.elapsedRealtime()
        if (force || now - lastStatusUpdate >= 1000L) {
            lastStatusUpdate = now
            MonitorNotification.update(this, message)
        }
    }

    private fun bytesToFloats(bytes: ByteArray): FloatArray {
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(bytes.size / 4) { buffer.getFloat() }
    }

    private fun imageProxyToBitmap(proxy: ImageProxy): Bitmap? {
        return try {
            val image = proxy.image ?: return null
            val width = image.width
            val height = image.height
            val planes = image.planes
            val yPlane = planes[0]
            val uPlane = planes[1]
            val vPlane = planes[2]
            val nv21 = ByteArray(width * height * 3 / 2)
            var offset = 0
            val yBuffer = yPlane.buffer
            for (row in 0 until height) {
                val rowStart = row * yPlane.rowStride
                for (col in 0 until width) nv21[offset++] = yBuffer.get(rowStart + col * yPlane.pixelStride)
            }
            val chromaHeight = height / 2
            val chromaWidth = width / 2
            val uBuffer = uPlane.buffer
            val vBuffer = vPlane.buffer
            for (row in 0 until chromaHeight) {
                for (col in 0 until chromaWidth) {
                    nv21[offset++] = vBuffer.get(row * vPlane.rowStride + col * vPlane.pixelStride)
                    nv21[offset++] = uBuffer.get(row * uPlane.rowStride + col * uPlane.pixelStride)
                }
            }
            val out = ByteArrayOutputStream()
            YuvImage(nv21, android.graphics.ImageFormat.NV21, width, height, null)
                .compressToJpeg(Rect(0, 0, width, height), 85, out)
            val raw = BitmapFactory.decodeByteArray(out.toByteArray(), 0, out.size()) ?: return null
            val rotation = proxy.imageInfo.rotationDegrees
            if (rotation == 0) raw else {
                val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
                Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true).also { raw.recycle() }
            }
        } catch (_: Exception) { null }
    }

    override fun onDestroy() {
        serviceAlive = false
        stopCamera()
        if (receiverRegistered) {
            try { unregisterReceiver(screenReceiver) } catch (_: Exception) {}
        }
        detector.close()
        engine.close()
        worker.shutdown()
        super.onDestroy()
    }
}

object MonitorNotification {
    private const val CHANNEL_ID = "child_monitor_status"
    private const val NOTIFICATION_ID = 1201
    private const val BOOT_NOTIFICATION_ID = 1202

    fun createChannel(context: Context) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(CHANNEL_ID, "پایش خود قفل کودک", NotificationManager.IMPORTANCE_LOW).apply {
                description = "اعلان آشکار هنگام فعال بودن پایش دوربین"
                setShowBadge(false)
            }
            context.getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
        }
    }

    fun buildServiceNotification(context: Context, message: String): Notification {
        val stopIntent = Intent(context, ChildMonitorService::class.java).setAction(ChildMonitorService.ACTION_STOP)
        val stopPending = PendingIntent.getService(context, 1201, stopIntent, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
        val openIntent = context.packageManager.getLaunchIntentForPackage(context.packageName)
        val contentPending = openIntent?.let { PendingIntent.getActivity(context, 1202, it, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE) }
        return NotificationCompat.Builder(context, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_lock_idle_lock)
            .setContentTitle("خود قفل کودک")
            .setContentText(message)
            .setStyle(NotificationCompat.BigTextStyle().bigText(message))
            .setOngoing(true)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setContentIntent(contentPending)
            .addAction(android.R.drawable.ic_media_pause, "توقف پایش", stopPending)
            .build()
    }

    fun update(context: Context, message: String) {
        createChannel(context)
        context.getSystemService(NotificationManager::class.java).notify(NOTIFICATION_ID, buildServiceNotification(context, message))
    }

    fun showBootReminder(context: Context) {
        if (Build.VERSION.SDK_INT >= 33 && ContextCompat.checkSelfPermission(context, android.Manifest.permission.POST_NOTIFICATIONS) != android.content.pm.PackageManager.PERMISSION_GRANTED) return
        if (!androidx.core.app.NotificationManagerCompat.from(context).areNotificationsEnabled()) return
        createChannel(context)
        val launch = context.packageManager.getLaunchIntentForPackage(context.packageName) ?: return
        val pending = PendingIntent.getActivity(context, 1203, launch, PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE)
        val notification = NotificationCompat.Builder(context, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_lock_idle_lock)
            .setContentTitle("خود قفل کودک آماده راه‌اندازی است")
            .setContentText("برای شروع پایش دوربین، برنامه را باز و پایش پس‌زمینه را فعال کنید.")
            .setAutoCancel(true)
            .setContentIntent(pending)
            .setPriority(NotificationCompat.PRIORITY_DEFAULT)
            .build()
        context.getSystemService(NotificationManager::class.java).notify(BOOT_NOTIFICATION_ID, notification)
    }
}