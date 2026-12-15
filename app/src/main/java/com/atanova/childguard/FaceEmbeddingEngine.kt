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
 * TFLite port of Intel face-reidentification-retail-0095.
 * The pinned converted model uses NHWC RGB float input normalized to [-1, 1].
 * A five-point affine alignment is required by the original model card.
 */
class FaceEmbeddingEngine(context: Context) : Closeable {
    private val interpreter: Interpreter
    private val input: ByteBuffer
    private val inputShape: IntArray
    private val outputShape: IntArray

    init {
        val modelBytes = context.assets.open("intel0095_float32.tflite").use { it.readBytes() }
        val modelBuffer = ByteBuffer.allocateDirect(modelBytes.size).order(ByteOrder.nativeOrder())
        modelBuffer.put(modelBytes)
        modelBuffer.rewind()
        interpreter = Interpreter(modelBuffer, Interpreter.Options().setNumThreads(2))

        inputShape = interpreter.getInputTensor(0).shape()
        outputShape = interpreter.getOutputTensor(0).shape()
        require(inputShape.contentEquals(intArrayOf(1, 128, 128, 3))) {
            "Unexpected face model input tensor: ${inputShape.contentToString()}"
        }
        require(outputShape.fold(1) { a, b -> a * b } == 256) {
            "Unexpected face model output tensor: ${outputShape.contentToString()}"
        }
        input = ByteBuffer.allocateDirect(1 * 128 * 128 * 3 * 4).order(ByteOrder.nativeOrder())
    }

    fun embed(bitmap: Bitmap, face: Face): FloatArray? {
        val left = face.getLandmark(FaceLandmark.LEFT_EYE)?.position ?: return null
        val right = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position ?: return null
        val nose = face.getLandmark(FaceLandmark.NOSE_BASE)?.position ?: return null
        val mouthLeft = face.getLandmark(FaceLandmark.MOUTH_LEFT)?.position ?: return null
        val mouthRight = face.getLandmark(FaceLandmark.MOUTH_RIGHT)?.position ?: return null

        val aligned = alignFivePoints(
            bitmap,
            floatArrayOf(left.x, left.y, right.x, right.y, nose.x, nose.y,
                mouthLeft.x, mouthLeft.y, mouthRight.x, mouthRight.y)
        ) ?: return null

        try {
            input.rewind()
            val pixels = IntArray(128 * 128)
            aligned.getPixels(pixels, 0, 128, 0, 0, 128, 128)
            for (pixel in pixels) {
                // Converted TFLite wrapper expects RGB in [-1, 1], NHWC.
                input.putFloat(Color.red(pixel) / 127.5f - 1f)
                input.putFloat(Color.green(pixel) / 127.5f - 1f)
                input.putFloat(Color.blue(pixel) / 127.5f - 1f)
            }
            input.rewind()

            val output: Any = when (outputShape.size) {
                2 -> Array(1) { FloatArray(256) }
                4 -> Array(1) { Array(256) { Array(1) { FloatArray(1) } } }
                else -> throw IllegalStateException("Unsupported output tensor: ${outputShape.contentToString()}")
            }
            interpreter.run(input, output)
            val vector = when (val value = output) {
                is Array<*> -> when (val first = value[0]) {
                    is FloatArray -> first.copyOf()
                    is Array<*> -> {
                        val result = FloatArray(256)
                        var k = 0
                        for (channel in first) {
                            val row = channel as Array<*>
                            for (height in row) {
                                val cols = height as FloatArray
                                for (v in cols) result[k++] = v
                            }
                        }
                        result
                    }
                    else -> return null
                }
                else -> return null
            }
            if (vector.size != 256 || vector.any { !it.isFinite() }) return null
            var normSquared = 0.0
            for (v in vector) normSquared += v.toDouble() * v.toDouble()
            val norm = sqrt(normSquared)
            if (!norm.isFinite() || norm <= 1e-12) return null
            for (i in vector.indices) vector[i] = (vector[i] / norm).toFloat()
            return vector
        } finally {
            aligned.recycle()
        }
    }

    private fun alignFivePoints(source: Bitmap, points: FloatArray): Bitmap? {
        if (points.size != 10) return null
        // Intel Open Model Zoo reference landmarks, scaled to a 128x128 crop.
        val target = floatArrayOf(
            40.3928f, 59.0815f,   // left eye
            87.3757f, 59.0815f,   // right eye
            64.0336f, 81.9847f,   // nose tip
            44.7324f, 105.5606f,  // left mouth corner
            83.3344f, 105.5606f   // right mouth corner
        )
        val transform = Matrix()
        if (!transform.setPolyToPoly(points, 0, target, 0, 5)) return null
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
