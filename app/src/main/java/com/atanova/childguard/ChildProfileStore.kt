package com.atanova.childguard

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * Stores child face-embedding vectors encrypted with an Android Keystore AES-GCM key.
 * Raw enrollment photos are not stored by this class.
 */
class ChildProfileStore(context: Context) {
    private val file = File(context.filesDir, "child-reference.enc")
    private val alias = "ata_child_profile_key"

    fun save(imageBytes: ByteArray) = saveAll(listOf(imageBytes))

    fun saveAll(images: List<ByteArray>) {
        require(images.isNotEmpty() && images.size <= 5) { "Choose between 1 and 5 images." }
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        val outputBytes = ByteArrayOutputStream()
        DataOutputStream(outputBytes).use { output ->
            output.writeInt(images.size)
            images.forEach { bytes ->
                cipher.init(Cipher.ENCRYPT_MODE, getOrCreateKey())
                val encrypted = cipher.doFinal(bytes)
                val iv = cipher.iv
                output.writeInt(iv.size)
                output.write(iv)
                output.writeInt(encrypted.size)
                output.write(encrypted)
            }
        }
        file.writeBytes(outputBytes.toByteArray())
    }

    fun loadAll(): List<ByteArray> {
        if (!hasProfile()) return emptyList()
        val input = DataInputStream(ByteArrayInputStream(file.readBytes()))
        input.use {
            val count = it.readInt()
            require(count in 1..5) { "Invalid child profile." }
            return List(count) {
                val ivSize = input.readInt()
                require(ivSize in 12..16)
                val iv = ByteArray(ivSize).also(input::readFully)
                val encryptedSize = input.readInt()
                require(encryptedSize in 16..20_000_000)
                val encrypted = ByteArray(encryptedSize).also(input::readFully)
                val cipher = Cipher.getInstance("AES/GCM/NoPadding")
                cipher.init(Cipher.DECRYPT_MODE, getOrCreateKey(), GCMParameterSpec(128, iv))
                cipher.doFinal(encrypted)
            }
        }
    }

    fun hasProfile(): Boolean = file.exists() && file.length() > 20

    fun delete(): Boolean {
        val fileDeleted = !file.exists() || file.delete()
        val keyStore = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        if (keyStore.containsAlias(alias)) keyStore.deleteEntry(alias)
        return fileDeleted
    }

    private fun getOrCreateKey(): SecretKey {
        val keyStore = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        val existing = keyStore.getKey(alias, null) as? SecretKey
        if (existing != null) return existing

        val generator = KeyGenerator.getInstance(
            KeyProperties.KEY_ALGORITHM_AES,
            "AndroidKeyStore"
        )
        generator.init(
            KeyGenParameterSpec.Builder(
                alias,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
            )
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setRandomizedEncryptionRequired(true)
                .build()
        )
        return generator.generateKey()
    }
}
