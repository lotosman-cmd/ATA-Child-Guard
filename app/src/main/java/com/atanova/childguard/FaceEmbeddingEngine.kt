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
        // The upstream Intel0095 pipeline fits eyes + nose tip + mouth centre
        // to the ArcFace 112 template, then maps that template to Intel's 96x112.
        val src = doubleArrayOf(
            points[0].toDouble(), points[1].toDouble(),
            points[2].toDouble(), points[3].toDouble(),
            points[4].toDouble(), points[5].toDouble(),
            (points[6] + points[8]) / 2.0, (points[7] + points[9]) / 2.0
        )
        val dst = doubleArrayOf(
            38.2946, 51.6963,
            73.5318, 51.5014,
            56.0252, 71.7366,
            (41.5493 + 70.7299) / 2.0, (92.3655 + 92.2041) / 2.0
        )
        val n = 4
        var msx = 0.0; var msy = 0.0; var mdx = 0.0; var mdy = 0.0
        for (i in 0 until n) {
            msx += src[2*i]; msy += src[2*i+1]
            mdx += dst[2*i]; mdy += dst[2*i+1]
        }
        msx /= n; msy /= n; mdx /= n; mdy /= n
        var denom = 0.0; var numA = 0.0; var numB = 0.0
        for (i in 0 until n) {
            val x = src[2*i] - msx
            val y = src[2*i+1] - msy
            val u = dst[2*i] - mdx
            val v = dst[2*i+1] - mdy
            denom += x*x + y*y
            numA += x*u + y*v
            numB += x*v - y*u
        }
        if (denom <= 1e-9) return null
        val a = numA / denom
        val b = numB / denom
        val tx = mdx - (a*msx - b*msy)
        val ty = mdy - (b*msx + a*msy)
        // K maps the 112x112 ArcFace template to Intel0095's 96x112 input.
        val sx = 128.0 / 96.0
        val sy = 128.0 / 112.0
        val matrixValues = floatArrayOf(
            (sx*a).toFloat(), (-sx*b).toFloat(), (sx*tx - 8.0*sx).toFloat(),
            (sy*b).toFloat(), (sy*a).toFloat(), (sy*ty).toFloat(),
            0f, 0f, 1f
        )
        val transform = Matrix().apply { setValues(matrixValues) }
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
