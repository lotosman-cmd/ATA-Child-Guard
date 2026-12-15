package com.atanova.childguard

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceLandmark
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.sqrt

/**
 * Offline face embedding engine using Intel Open Model Zoo face-reidentification-retail-0095.
 * Input: aligned 128x128 BGR image. Output: L2-normalized 256-d vector.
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
        val nose = face.getLandmark(FaceLandmark.NOSE_BASE)?.position ?: return null
        val aligned = alignEyes(bitmap, left.x, left.y, right.x, right.y, nose.x, nose.y) ?: return null
        try {
            input.rewind()
            val pixels = IntArray(128 * 128)
            aligned.getPixels(pixels, 0, 128, 0, 0, 128, 128)
            for (pixel in pixels) {
                input.putFloat(Color.blue(pixel).toFloat())
                input.putFloat(Color.green(pixel).toFloat())
                input.putFloat(Color.red(pixel).toFloat())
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

    private fun alignEyes(source: Bitmap, lx: Float, ly: Float, rx: Float, ry: Float, noseX: Float, noseY: Float): Bitmap? {
        val leftX = 40.3928f
        val leftY = 59.0815f
        val rightX = 87.3757f
        val rightY = 58.8599f
        val targetNoseX = 64.0336f
        val targetNoseY = 81.9847f
        val src = floatArrayOf(lx, ly, rx, ry, noseX, noseY)
        val dst = floatArrayOf(leftX, leftY, rightX, rightY, targetNoseX, targetNoseY)
        val transform = Matrix()
        if (!transform.setPolyToPoly(src, 0, dst, 0, 3)) return null
        val result = Bitmap.createBitmap(128, 128, Bitmap.Config.ARGB_8888)
        Canvas(result).drawBitmap(source, transform, Paint(Paint.FILTER_BITMAP_FLAG))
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
