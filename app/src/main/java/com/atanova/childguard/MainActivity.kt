package com.atanova.childguard

import android.Manifest
import android.app.Activity
import android.app.admin.DevicePolicyManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Bundle
import android.os.SystemClock
import android.net.Uri
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var status: TextView
    private lateinit var timerText: TextView
    private lateinit var dpm: DevicePolicyManager
    private lateinit var admin: ComponentName
    private val executor = Executors.newSingleThreadExecutor()
    private var cameraProvider: ProcessCameraProvider? = null
    private var childSession = true
    private var startedAt = 0L
    private var lockedDemo = false
    private val profileStore by lazy { ChildProfileStore(this) }
    private val profilePicker = registerForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) validateAndSaveChildPhoto(uri)
    }
    private val detector by lazy {
        FaceDetection.getClient(
            FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .build()
        )
    }

    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else status.text = "برای آزمایش، مجوز دوربین لازم است."
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        dpm = getSystemService(Context.DEVICE_POLICY_SERVICE) as DevicePolicyManager
        admin = ComponentName(this, ChildAdminReceiver::class.java)
        buildUi()
    }

    private fun buildUi() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(22, 24, 22, 18)
            setBackgroundColor(Color.rgb(245, 247, 250))
            layoutDirection = LinearLayout.LAYOUT_DIRECTION_RTL
        }
        fun text(value: String, size: Float, bold: Boolean = false): TextView =
            TextView(this).apply {
                text = value
                textSize = size
                setTextColor(Color.rgb(30, 43, 55))
                gravity = Gravity.CENTER
                if (bold) setTypeface(null, android.graphics.Typeface.BOLD)
                setPadding(4, 9, 4, 9)
            }
        root.addView(text("خود قفل کودک", 25f, true))
        root.addView(text("نسخه آزمایشی ۰٫۵", 13f))
        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f).apply {
                setMargins(0, 12, 0, 12)
            }
        }
        root.addView(previewView)
        status = text("برای شروع، نوع شروع استفاده را انتخاب کنید.", 15f, true)
        root.addView(status)
        timerText = text("۰۰:۱۰", 28f, true)
        root.addView(timerText)
        val enroll = Button(this).apply { text = "ثبت عکس مرجع کودک"; setOnClickListener { profilePicker.launch("image/*") } }
        val child = Button(this).apply { text = "کودک گوشی را باز کرده"; setOnClickListener { childSession = true; resetTimer(); status.text = "حالت کودک: تشخیص حضور چهره آغاز می‌شود." ; ensureCamera() } }
        val adult = Button(this).apply { text = "بزرگسال گوشی را باز کرده"; setOnClickListener { childSession = false; resetTimer(); status.text = "حالت بزرگسال: این نوبت از قفل آزمایشی معاف است." } }
        val start = Button(this).apply { text = "شروع دوربین جلو"; setOnClickListener { ensureCamera() } }
        val adminButton = Button(this).apply { text = "فعال‌سازی مجوز قفل صفحه"; setOnClickListener { requestAdmin() } }
        val testLock = Button(this).apply { text = "آزمایش قفل واقعی صفحه"; setOnClickListener { lockForTest() } }
        val reset = Button(this).apply { text = "شروع نوبت جدید"; setOnClickListener { childSession = true; lockedDemo = false; resetTimer(); status.text = "نوبت جدید: حالت کودک انتخاب شد." } }
        listOf(enroll, child, adult, start, adminButton, testLock, reset).forEach { root.addView(it, LinearLayout.LayoutParams(-1, -2)) }
        root.addView(text("عکس مرجع کودک به‌صورت رمزگذاری‌شده روی همین گوشی ذخیره می‌شود. این نسخه هنوز تطبیق هویت با عکس مرجع را انجام نمی‌دهد؛ بنابراین قفل خودکار هویتی فعال نیست.", 12f))
        setContentView(root)
    }


    private fun validateAndSaveChildPhoto(uri: Uri) {
        try {
            val image = InputImage.fromFilePath(this, uri)
            detector.process(image)
                .addOnSuccessListener { faces ->
                    if (faces.size != 1) {
                        status.text = "برای ثبت، تصویری با دقیقاً یک چهره واضح انتخاب کنید."
                        return@addOnSuccessListener
                    }
                    try {
                        val bytes = contentResolver.openInputStream(uri)?.use { it.readBytes() }
                            ?: throw IllegalStateException("امکان خواندن تصویر نیست")
                        profileStore.save(bytes)
                        status.text = "عکس مرجع با رمزگذاری محلی ثبت شد. تطبیق هویت هنوز در نسخه بعدی اضافه می‌شود."
                    } catch (_: Exception) {
                        status.text = "ذخیره امن عکس ناموفق بود."
                    }
                }
                .addOnFailureListener { status.text = "چهره در عکس بررسی نشد؛ تصویر دیگری انتخاب کنید." }
        } catch (_: Exception) {
            status.text = "بازکردن تصویر ناموفق بود."
        }
    }

    private fun ensureCamera() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera()
        else cameraPermission.launch(Manifest.permission.CAMERA)
    }

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            val provider = future.get()
            cameraProvider = provider
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val analysis = ImageAnalysis.Builder().setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
            analysis.setAnalyzer(executor) { proxy ->
                val media = proxy.image
                if (media == null) { proxy.close(); return@setAnalyzer }
                val input = InputImage.fromMediaImage(media, proxy.imageInfo.rotationDegrees)
                detector.process(input)
                    .addOnSuccessListener { faces ->
                        runOnUiThread {
                            if (!childSession) {
                                status.text = "حالت بزرگسال فعال است؛ این نوبت معاف است."
                                timerText.text = "معاف"
                            } else if (faces.isNotEmpty() && !lockedDemo) {
                                if (startedAt == 0L) startedAt = SystemClock.elapsedRealtime()
                                val elapsed = (SystemClock.elapsedRealtime() - startedAt) / 1000
                                val remaining = (10 - elapsed).coerceAtLeast(0)
                                timerText.text = "۰۰:%02d".format(remaining)
                                status.text = if (remaining == 0L) {
                                    lockedDemo = true
                                    "۱۰ ثانیه کامل شد؛ حضور چهره تشخیص داده شد. قفل خودکار عمداً غیرفعال است تا هویت کودک اشتباه تشخیص داده نشود."
                                } else "چهره در تصویر دیده شد؛ شمارش پیوسته در حال انجام است."
                            } else if (faces.isEmpty() && !lockedDemo) {
                                resetTimer()
                                status.text = "چهره‌ای دیده نمی‌شود؛ شمارش از صفر شروع خواهد شد."
                            }
                        }
                    }
                    .addOnFailureListener { runOnUiThread { status.text = "خطا در تحلیل تصویر." } }
                    .addOnCompleteListener { proxy.close() }
            }
            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis)
                status.text = if (childSession) "دوربین جلو فعال شد؛ در انتظار چهره." else "حالت بزرگسال؛ این نوبت معاف است."
            } catch (_: Exception) { status.text = "راه‌اندازی دوربین ناموفق بود." }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun resetTimer() {
        startedAt = 0L
        lockedDemo = false
        timerText.text = "۰۰:۱۰"
    }

    private fun requestAdmin() {
        if (dpm.isAdminActive(admin)) {
            status.text = "مجوز مدیر دستگاه فعال است."
            return
        }
        val intent = Intent(DevicePolicyManager.ACTION_ADD_DEVICE_ADMIN).apply {
            putExtra(DevicePolicyManager.EXTRA_DEVICE_ADMIN, admin)
            putExtra(DevicePolicyManager.EXTRA_ADD_EXPLANATION, "این مجوز فقط برای قفل‌کردن صفحه با درخواست کاربر استفاده می‌شود.")
        }
        startActivityForResult(intent, 41)
    }

    private fun lockForTest() {
        if (!dpm.isAdminActive(admin)) {
            status.text = "ابتدا مجوز قفل صفحه را فعال کنید."
            return
        }
        dpm.lockNow()
    }

    override fun onDestroy() {
        cameraProvider?.unbindAll()
        detector.close()
        executor.shutdown()
        super.onDestroy()
    }
}
