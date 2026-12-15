package com.atanova.childguard

import android.Manifest
import android.app.Activity
import android.app.admin.DevicePolicyManager
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.os.Bundle
import android.os.SystemClock
import android.net.Uri
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.exifinterface.media.ExifInterface
import androidx.camera.core.ImageProxy
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import java.util.concurrent.Executors
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MainActivity : AppCompatActivity() {
    private lateinit var previewView: PreviewView
    private lateinit var status: TextView
    private lateinit var timerText: TextView
    private lateinit var dpm: DevicePolicyManager
    private lateinit var admin: ComponentName
    private lateinit var embeddingEngine: FaceEmbeddingEngine
    private var childEmbeddings: List<FloatArray> = emptyList()
    private var frameBusy = false
    private val executor = Executors.newSingleThreadExecutor()
    private var cameraProvider: ProcessCameraProvider? = null
    private var childSession = true
    private var startedAt = 0L
    private var blinkClosedSeen = false
    private var blinkChallengeDone = false
    private var lockedDemo = false
    private var showHelp = false
    private var cameraEnabled = false
    private var monitorRequested = false
    private val profileStore by lazy { ChildProfileStore(this) }
    private val profilePicker = registerForActivityResult(ActivityResultContracts.GetMultipleContents()) { uris ->
        if (uris.isNotEmpty()) validateAndSaveChildPhotos(uris.take(5))
    }
    private val cameraEnrollment = registerForActivityResult(ActivityResultContracts.TakePicturePreview()) { bitmap ->
        if (bitmap != null) validateAndSaveChildBitmap(bitmap)
        else status.text = "عکس‌برداری لغو شد؛ اطلاعات قبلی تغییری نکرد."
    }
    private val detector by lazy {
        FaceDetection.getClient(
            FaceDetectorOptions.Builder()
                .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
                .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
                .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_ALL)
                .build()
        )
    }

    private val notificationPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { }
    private val cameraPermission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) { if (monitorRequested) startBackgroundMonitor() else startCamera() } else status.text = "برای پایش، مجوز دوربین لازم است."
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        dpm = getSystemService(Context.DEVICE_POLICY_SERVICE) as DevicePolicyManager
        admin = ComponentName(this, ChildAdminReceiver::class.java)
        embeddingEngine = FaceEmbeddingEngine(this)
        if (android.os.Build.VERSION.SDK_INT >= 33 &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            notificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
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
        root.addView(text("نسخه ۱٫۲٫۰", 13f))
        if (showHelp) {
            root.addView(text("راهنمای استفاده", 22f, true))
            root.addView(text("۱) ابتدا از بخش ثبت عکس کودک یا ثبت عکس مستقیم با دوربین، نمونه چهره کودک را ثبت کنید. عکس باید واضح و ترجیحاً روبه‌رو باشد و در هر عکس فقط یک چهره دیده شود.", 15f))
            root.addView(text("۲) برای قفل واقعی صفحه، فعال‌سازی مجوز قفل صفحه را بزنید و مجوز مدیر دستگاه را در Android تأیید کنید. بدون این مجوز قفل واقعی اجرا نخواهد شد.", 15f))
            root.addView(text("۳) اگر کودک گوشی را باز کرده است، حالت کودک را انتخاب کنید. دوربین جلو چهره را بررسی می‌کند؛ برای عبور از بررسی اولیه باید یک بار پلک بزند. با تطبیق چهره و حضور پیوسته ۱۰ ثانیه‌ای، صفحه قفل می‌شود.", 15f))
            root.addView(text("۴) اگر بزرگسال گوشی را باز کرده است، حالت بزرگسال را انتخاب کنید تا همان نوبت استفاده از قفل خودکار معاف شود.", 15f))
            root.addView(text("۵) برای پایش بدون باز بودن صفحه اصلی، دکمه فعال‌سازی پایش پس‌زمینه را بزنید. هنگام فعال بودن پایش، اعلان دائمی سیستم نمایش داده می‌شود و از همان اعلان می‌توانید پایش را متوقف کنید.", 15f))
            root.addView(text("۶) پس از راه‌اندازی مجدد گوشی، به دلیل محدودیت دسترسی دوربین در پس‌زمینه، برنامه فقط اعلان یادآوری نشان می‌دهد؛ برای شروع دوباره پایش باید برنامه را باز کنید و دکمه پایش را بزنید. در Xiaomi، اجرای خودکار برنامه و محدودیت باتری را نیز در تنظیمات گوشی بررسی کنید.", 15f))
            root.addView(text("۷) با شروع نوبت جدید، بررسی از ابتدا آغاز می‌شود. با حذف اطلاعات چهره کودک می‌توانید نمونه‌های رمزگذاری‌شده را از گوشی حذف کنید.", 15f))
            root.addView(text("نکات مهم و حریم خصوصی", 18f, true))
            root.addView(text("برنامه آفلاین کار می‌کند. عکس خام دوربین ذخیره نمی‌شود؛ فقط بردار عددی ویژگی چهره به‌صورت رمزگذاری‌شده نگهداری می‌شود. برنامه‌های عادی Android نمی‌توانند تشخیص دهند چه کسی قفل سیستم را باز کرده است؛ بنابراین انتخاب حالت کودک یا بزرگسال باید دستی انجام شود. بررسی پلک تضمین قطعی در برابر عکس یا ویدئو نیست. دوربین در پایش پس‌زمینه با مجوز کاربر و اعلان آشکار فعال می‌ماند؛ برنامه دوربین مخفی نیست.", 14f))
            root.addView(text("ارتباط با سازنده", 20f, true))
            root.addView(text("ATA Nova Apps", 17f, true))
            root.addView(text("توسعه‌دهنده و ارائه‌دهنده اپلیکیشن‌های کاربردی در زمینه آموزشی ، افزایش توانمندی و تغییر دیدگاه", 13f))
            val email = text("ایمیل: Lotosman@gmail.com", 14f)
            email.setTextColor(Color.rgb(25, 105, 180))
            email.setOnClickListener { startActivity(Intent(Intent.ACTION_SENDTO, Uri.parse("mailto:Lotosman@gmail.com"))) }
            root.addView(email)
            val telegram = text("تلگرام: @HeavenlyTiger", 14f)
            telegram.setTextColor(Color.rgb(25, 105, 180))
            telegram.setOnClickListener { startActivity(Intent(Intent.ACTION_VIEW, Uri.parse("https://t.me/HeavenlyTiger"))) }
            root.addView(telegram)
            val back = Button(this).apply { text = "بازگشت"; setOnClickListener { showHelp = false; buildUi() } }
            root.addView(back, LinearLayout.LayoutParams(-1, -2))
            val scroll = ScrollView(this).apply { isFillViewport = true; addView(root) }
            setContentView(scroll)
            return
        }
        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            layoutParams = LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(240)).apply {
                setMargins(0, 12, 0, 12)
            }
        }
        root.addView(previewView)
        status = text("برای شروع، نوع شروع استفاده را انتخاب کنید.", 15f, true)
        root.addView(status)
        timerText = text("۰۰:۱۰", 28f, true)
        root.addView(timerText)
        val help = Button(this).apply { text = "راهنما"; setOnClickListener { stopCamera(); showHelp = true; buildUi() } }
        val enroll = Button(this).apply { text = "ثبت ۱ تا ۵ عکس کودک"; setOnClickListener { profilePicker.launch("image/*") } }
        val enrollCamera = Button(this).apply { text = "ثبت عکس مستقیم با دوربین"; setOnClickListener { getSharedPreferences("monitor", MODE_PRIVATE).edit().putBoolean("child_mode", false).apply(); stopService(Intent(this@MainActivity, ChildMonitorService::class.java)); stopCamera(); cameraEnrollment.launch(null) } }
        val child = Button(this).apply { text = "کودک گوشی را باز کرده"; setOnClickListener { childSession = true; getSharedPreferences("monitor", MODE_PRIVATE).edit().putBoolean("child_mode", true).apply(); resetTimer(); resetLivenessChallenge(); setStatus("حالت کودک: برای ادامه پایش، دوربین جلو در سرویس پس‌زمینه فعال می‌شود."); ensureBackgroundMonitor() } }
        val adult = Button(this).apply { text = "بزرگسال گوشی را باز کرده"; setOnClickListener { childSession = false; getSharedPreferences("monitor", MODE_PRIVATE).edit().putBoolean("child_mode", false).apply(); stopService(Intent(this@MainActivity, ChildMonitorService::class.java)); stopCamera(); resetTimer(); timerText.text = "معاف"; status.text = "حالت بزرگسال: این نوبت از قفل معاف است؛ پایش دوربین متوقف شد." } }
        val start = Button(this).apply { text = "فعال‌سازی پایش پس‌زمینه"; setOnClickListener { childSession = true; getSharedPreferences("monitor", MODE_PRIVATE).edit().putBoolean("child_mode", true).apply(); ensureBackgroundMonitor() } }
        val adminButton = Button(this).apply { text = "فعال‌سازی مجوز قفل صفحه"; setOnClickListener { requestAdmin() } }
        val testLock = Button(this).apply { text = "آزمایش قفل واقعی صفحه"; setOnClickListener { lockForTest() } }
        val reset = Button(this).apply { text = "شروع نوبت جدید"; setOnClickListener { childSession = true; lockedDemo = false; getSharedPreferences("monitor", MODE_PRIVATE).edit().putBoolean("child_mode", true).apply(); resetTimer(); resetLivenessChallenge(); status.text = "نوبت جدید: حالت کودک انتخاب شد. برای ادامه پایش، دکمه فعال‌سازی پایش پس‌زمینه را بزنید." } }
        val deleteProfile = Button(this).apply {
            text = "حذف اطلاعات چهره کودک"
            setOnClickListener {
                android.app.AlertDialog.Builder(this@MainActivity)
                    .setTitle("حذف اطلاعات چهره")
                    .setMessage("نمونه‌های رمزگذاری‌شده چهره کودک و کلید رمزگذاری آن از این گوشی حذف شوند؟")
                    .setNegativeButton("انصراف", null)
                    .setPositiveButton("حذف") { _, _ ->
                        getSharedPreferences("monitor", MODE_PRIVATE).edit().putBoolean("child_mode", false).apply()\n                        stopService(Intent(this@MainActivity, ChildMonitorService::class.java))\n                        val deleted = profileStore.delete()
                        childEmbeddings = emptyList()
                        resetTimer()
                        resetLivenessChallenge()
                        status.text = if (deleted) "اطلاعات چهره کودک حذف شد." else "حذف اطلاعات انجام نشد؛ دوباره تلاش کنید."
                    }
                    .show()
            }
        }
        listOf(help, enroll, enrollCamera, child, adult, start, adminButton, testLock, reset, deleteProfile).forEach { root.addView(it, LinearLayout.LayoutParams(-1, -2)) }
        root.addView(text("۱ تا ۵ نمونه چهره به بردارهای عددی هویت تبدیل و رمزگذاری می‌شوند. قفل پس از تطبیق مداوم چهره با نمونه ثبت‌شده آزمایش می‌شود؛ آستانه باید روی گوشی واقعی ارزیابی شود.", 12f))
        val scroll = ScrollView(this).apply { isFillViewport = true; addView(root) }
        setContentView(scroll)
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    private fun stopCamera() {
        cameraEnabled = false
        cameraProvider?.unbindAll()
        frameBusy = false
    }

    private fun setStatus(message: String) {
        runOnUiThread { if (!isFinishing && !showHelp && ::status.isInitialized) status.text = message }
    }

    private fun validateAndSaveChildBitmap(bitmap: Bitmap) {
        status.text = "در حال بررسی عکس گرفته‌شده با دوربین..."
        detector.process(InputImage.fromBitmap(bitmap, 0))
            .addOnSuccessListener(executor) { faces ->
                val vector = if (faces.size == 1) embeddingEngine.embed(bitmap, faces[0]) else null
                bitmap.recycle()
                runOnUiThread {
                    if (vector == null) {
                        status.text = "ثبت انجام نشد؛ باید فقط یک چهره واضح و روبه‌رو در عکس باشد."
                    } else {
                        try {
                            val encoded = floatsToBytes(vector)
                            profileStore.saveAll(listOf(encoded))
                            childEmbeddings = listOf(vector)
                            resetTimer()
                            resetLivenessChallenge()
                            status.text = "نمونه چهره گرفته‌شده با دوربین، به‌صورت رمزگذاری‌شده ثبت شد."
                        } catch (_: Exception) {
                            status.text = "ذخیره امن نمونه دوربین ناموفق بود."
                        }
                    }
                }
            }
            .addOnFailureListener(executor) {
                bitmap.recycle()
                runOnUiThread { status.text = "تحلیل عکس دوربین ناموفق بود." }
            }
    }

    private fun validateAndSaveChildPhotos(uris: List<Uri>) {
        status.text = "در حال استخراج ویژگی چهره از عکس‌ها..."
        processEnrollmentPhoto(uris.take(5), 0, mutableListOf())
    }

    private fun processEnrollmentPhoto(uris: List<Uri>, index: Int, vectors: MutableList<ByteArray>) {
        if (index >= uris.size) {
            if (vectors.isEmpty()) {
                setStatus("هیچ نمونه معتبری ثبت نشد. عکس واضح و روبه‌رو انتخاب کنید.")
                return
            }
            try {
                profileStore.saveAll(vectors)
                childEmbeddings = vectors.map { bytesToFloats(it) }
                setStatus("${vectors.size} نمونه هویت کودک به‌صورت رمزگذاری‌شده ثبت شد.")
            } catch (_: Exception) {
                setStatus("ذخیره امن ویژگی‌های چهره ناموفق بود.")
            }
            return
        }
        val uri = uris[index]
        try {
            val orientation = contentResolver.openInputStream(uri)?.use {
                ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
            } ?: ExifInterface.ORIENTATION_NORMAL
            val raw = contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) }
            if (raw == null) {
                processEnrollmentPhoto(uris, index + 1, vectors)
                return
            }
            val matrix = Matrix()
            when (orientation) {
                ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
                ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
                ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
                ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.setScale(-1f, 1f)
                ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.setScale(1f, -1f)
            }
            val bitmap = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true)
            if (bitmap !== raw) raw.recycle()
            detector.process(InputImage.fromBitmap(bitmap, 0))
                .addOnSuccessListener(executor) { faces ->
                    if (faces.size == 1) {
                        val vector = embeddingEngine.embed(bitmap, faces[0])
                        if (vector != null) vectors.add(floatsToBytes(vector))
                    }
                    bitmap.recycle()
                    processEnrollmentPhoto(uris, index + 1, vectors)
                }
                .addOnFailureListener(executor) {
                    bitmap.recycle()
                    processEnrollmentPhoto(uris, index + 1, vectors)
                }
        } catch (_: Exception) {
            processEnrollmentPhoto(uris, index + 1, vectors)
        }
    }

    private fun floatsToBytes(values: FloatArray): ByteArray {
        val buffer = ByteBuffer.allocate(values.size * 4).order(ByteOrder.LITTLE_ENDIAN)
        values.forEach { buffer.putFloat(it) }
        return buffer.array()
    }

    private fun bytesToFloats(bytes: ByteArray): FloatArray {
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        return FloatArray(bytes.size / 4) { buffer.getFloat() }
    }

    private fun ensureBackgroundMonitor() {
        if (!profileStore.hasProfile()) {
            status.text = "ابتدا یک تا پنج عکس مرجع کودک را ثبت کنید؛ سپس پایش را فعال کنید."
            return
        }
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startBackgroundMonitor()
        } else {
            monitorRequested = true
            cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startBackgroundMonitor() {
        monitorRequested = false
        try {
            val intent = Intent(this, ChildMonitorService::class.java).setAction(ChildMonitorService.ACTION_START)
            ContextCompat.startForegroundService(this, intent)
            status.text = "پایش پس‌زمینه فعال شد. اعلان دائمی سیستم نشان می‌دهد دوربین در حال پایش است."
        } catch (_: Exception) {
            status.text = "شروع پایش پس‌زمینه ممکن نشد؛ برنامه را باز نگه دارید و مجوز دوربین و اعلان‌ها را بررسی کنید."
        }
    }

    private fun ensureCamera() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) startCamera()
        else cameraPermission.launch(Manifest.permission.CAMERA)
    }

    private fun startCamera() {
        cameraEnabled = true
        childEmbeddings = try { profileStore.loadAll().map { bytesToFloats(it) } } catch (_: Exception) { emptyList() }
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            if (!cameraEnabled || showHelp || isFinishing) return@addListener
            val provider = future.get()
            cameraProvider = provider
            val preview = Preview.Builder().build().also { it.setSurfaceProvider(previewView.surfaceProvider) }
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
            analysis.setAnalyzer(executor) { proxy ->
                if (!cameraEnabled || showHelp || isFinishing) { proxy.close(); return@setAnalyzer }
                if (frameBusy) { proxy.close(); return@setAnalyzer }
                frameBusy = true
                val bitmap = imageProxyToBitmap(proxy)
                proxy.close()
                if (bitmap == null) {
                    frameBusy = false
                    return@setAnalyzer
                }
                detector.process(InputImage.fromBitmap(bitmap, 0))
                    .addOnSuccessListener(executor) { faces ->
                        if (!cameraEnabled || showHelp || isFinishing) { bitmap.recycle(); frameBusy = false; return@addOnSuccessListener }
                        if (!childSession) {
                            runOnUiThread {
                                status.text = "حالت بزرگسال فعال است؛ این نوبت معاف است."
                                timerText.text = "معاف"
                            }
                            bitmap.recycle()
                            frameBusy = false
                            return@addOnSuccessListener
                        }
                        if (childEmbeddings.isEmpty()) {
                            runOnUiThread { status.text = "ابتدا عکس مرجع کودک را ثبت کنید؛ قفل خودکار غیرفعال است." }
                            bitmap.recycle()
                            frameBusy = false
                            return@addOnSuccessListener
                        }
                        val matched = if (faces.size == 1) {
                            val live = embeddingEngine.embed(bitmap, faces[0])
                            live != null && childEmbeddings.any { embeddingEngine.cosineSimilarity(live, it) >= 0.34f }
                        } else false
                        if (matched && !blinkChallengeDone) {
                            val face = faces[0]
                            val leftEye = face.leftEyeOpenProbability
                            val rightEye = face.rightEyeOpenProbability
                            if (leftEye != null && rightEye != null) {
                                if (leftEye < 0.25f && rightEye < 0.25f) blinkClosedSeen = true
                                if (blinkClosedSeen && leftEye > 0.65f && rightEye > 0.65f) blinkChallengeDone = true
                            }
                        }
                        val liveGatePassed = blinkChallengeDone
                        bitmap.recycle()
                        runOnUiThread {
                            if (matched && !lockedDemo && !liveGatePassed) {
                                resetTimer()
                                status.text = "چهره تطبیق دارد؛ برای شروع شمارش یک بار پلک بزنید."
                                timerText.text = "پلک"
                            } else if (matched && !lockedDemo) {
                                if (startedAt == 0L) startedAt = SystemClock.elapsedRealtime()
                                val elapsed = (SystemClock.elapsedRealtime() - startedAt) / 1000
                                val remaining = (10 - elapsed).coerceAtLeast(0)
                                timerText.text = "۰۰:%02d".format(remaining)
                                if (remaining == 0L) {
                                    lockedDemo = true
                                    timerText.text = "۰۰:۰۰"
                                    if (dpm.isAdminActive(admin)) {
                                        status.text = "چهره تطبیق یافت و ۱۰ ثانیه کامل شد؛ صفحه قفل می‌شود."
                                        dpm.lockNow()
                                    } else {
                                        status.text = "۱۰ ثانیه کامل شد؛ قفل انجام نشد. ابتدا مجوز مدیر دستگاه را فعال کنید و سپس نوبت جدید را آغاز کنید."
                                    }
                                } else {
                                    status.text = "چهره با نمونه ثبت‌شده تطبیق دارد؛ شمارش ادامه دارد."
                                }
                            } else if (!matched && !lockedDemo) {
                                resetTimer()
                                status.text = if (faces.size == 1) "چهره با نمونه کودک تطبیق ندارد؛ شمارش صفر شد." else "چهره یکتا و قابل تطبیق دیده نمی‌شود؛ شمارش صفر شد."
                            }
                        }
                        frameBusy = false
                    }
                    .addOnFailureListener(executor) {
                        bitmap.recycle()
                        frameBusy = false
                        runOnUiThread { status.text = "خطا در تحلیل چهره." }
                    }
            }
            try {
                provider.unbindAll()
                provider.bindToLifecycle(this, CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis)
                status.text = if (childSession) "دوربین فعال است؛ در انتظار تطبیق چهره و بررسی پلک." else "حالت بزرگسال؛ این نوبت معاف است."
            } catch (_: Exception) { status.text = "راه‌اندازی دوربین ناموفق بود." }
        }, ContextCompat.getMainExecutor(this))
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

    private fun resetLivenessChallenge() {
        blinkClosedSeen = false
        blinkChallengeDone = false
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
        stopCamera()
        detector.close()
        embeddingEngine.close()
        executor.shutdown()
        super.onDestroy()
    }
}
