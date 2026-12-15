package com.atanova.childguard

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceLandmark
import com.google.mlkit.vision.face.FaceLandmark
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/**
 * Offline face embedding engine using Intel Open Model Zoo face-reidentification-retail-0095.
 * Input: aligned 128x128 RGB, float values in [-1,1]. Output: L2-normalized 256-d vector.
 */
class FaceEmbeddingEngine(context: Context) : Closeable {
    private val interpreter: Interpreter
    private val input = ByteBuffer.allocateDirect(1 * 128 * 128 * 3 * 4).order(ByteOrder.nativeOrder())
    private val output = Array(1) { FloatArray(256) }

    init {
        val modelBytes = context.assets.open("intel0095_float32.tflite").use { it.readBytes() }
        val modelBuffer = ByteBuffer.allocateDirect(modelBytes.size).order(ByteOrder.nativeOrder())
        modelBuffer.put(modelBytes)
        modelBuffer.rewind()
        interpreter = Interpreter(modelBuffer, Interpreter.Options().setNumThreads(2))
    }

    fun embed(bitmap: Bitmap, face: Face): FloatArray? {
        val left = face.getLandmark(FaceLandmark.LEFT_EYE)?.position ?: return null
        val right = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position ?: return null
        val aligned = alignEyes(bitmap, left.x, left.y, right.x, right.y) ?: return null
        try {
            input.rewind()
            val pixels = IntArray(128 * 128)
            aligned.getPixels(pixels, 0, 128, 0, 0, 128, 128)
            for (pixel in pixels) {
                input.putFloat((Color.red(pixel) / 127.5f) - 1f)
                input.putFloat((Color.green(pixel) / 127.5f) - 1f)
                input.putFloat((Color.blue(pixel) / 127.5f) - 1f)
            }
            input.rewind()
            interpreter.run(input, output)
            val vector = output[0].copyOf()
            var norm = 0.0
            for (v in vector) norm += v.toDouble() * v.toDouble()
            norm = sqrt(norm)
            if (norm <= 0.0) return null
            for (i in vector.indices) vector[i] = (vector[i] / norm).toFloat()
            return vector
        } finally {
            aligned.recycle()
        }
    }

    private fun alignEyes(source: Bitmap, lx: Float, ly: Float, rx: Float, ry: Float): Bitmap? {
        val dx = rx - lx
        val dy = ry - ly
        val distance = kotlin.math.sqrt(dx * dx + dy * dy)
        if (distance < 12f) return null
        // Intel model's ArcFace-derived 128x128 template.
        val targetLeftX = 40.3928f
        val targetLeftY = 59.0815f
        val targetRightX = 87.3757f
        val targetRightY = 58.8599f
        val targetDx = targetRightX - targetLeftX
        val targetDy = targetRightY - targetLeftY
        val scale = kotlin.math.sqrt(targetDx * targetDx + targetDy * targetDy) / distance
        val angle = kotlin.math.atan2(targetDy, targetDx) - kotlin.math.atan2(dy, dx)
        val cos = kotlin.math.cos(angle) * scale
        val sin = kotlin.math.sin(angle) * scale
        val m = Matrix()
        val tx = targetLeftX - (cos * lx - sin * ly)
        val ty = targetLeftY - (sin * lx + cos * ly)
        m.setValues(floatArrayOf(cos, -sin, tx, sin, cos, ty, 0f, 0f, 1f))
        val result = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888)
        Canvas(result).drawBitmap(source, m, Paint(Paint.FILTER_BITMAP_FLAG))
        return result
    }

    fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        if (a.size != 256 || b.size != 256) return -1f
        var dot = 0f
        for (i in a.indices) dot += a[i] * b[i]
        return dot
    }

    override fun close() {
        interpreter.close()
    }
}
