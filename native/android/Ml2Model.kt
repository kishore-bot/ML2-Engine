package dev.ml2

import java.nio.ByteBuffer
import java.nio.CharBuffer
import java.nio.charset.CodingErrorAction

/** Zero threads, context or batch selects the corresponding Rust runtime default. */
data class ModelSettings(
    val threads: Int = 0,
    val context: Int = 0,
    val batch: Int = 0,
    val outputLimit: Int = 32
) {
    init {
        require(threads >= 0 && context >= 0 && batch >= 0)
        require(outputLimit > 0)
    }
}

/** Host view of the device. A null thermal status lets the library read AThermal. */
data class DeviceCondition(val thermalStatus: Int? = null, val powerSaver: Boolean = false) {
    init { require(thermalStatus == null || thermalStatus in 0..6) }
    internal val thermal get() = thermalStatus ?: -1
    internal val saver get() = if (powerSaver) 1 else 0
}

enum class Mode(internal val code: Int) { COMPLETE(0), CHAT(1) }
/** Actions of [Ml2Model.beginConversation], [Ml2Model.endConversation] and [Ml2Model.sendTurn]. */
private enum class ConversationAction(val code: Int) { BEGIN(0), END(1), TURN(2) }

enum class AdrenoAccess { UNSUPPORTED_PLATFORM, MISSING, DENIED, OPEN_FAILED, UNVERIFIED }
data class KgslVersion(val driverMajor: UInt, val driverMinor: UInt, val deviceMajor: UInt, val deviceMinor: UInt)
data class KgslIdentity(
    val deviceId: UInt?, val chipId: UInt?, val compatibility: KgslVersion?,
    val infoError: Int?, val versionError: Int?
)
data class AdrenoProbe(
    val access: AdrenoAccess, val osError: Int?, val modelLabel: String?,
    val identity: KgslIdentity? = null
)

enum class SubmissionStage(internal val code: Int) {
    UNSUPPORTED_PLATFORM(1), OPEN(2), IDENTITY(3), ALLOCATE(4), MAP(5),
    CONTEXT(6), SUBMIT(7), WAIT(8), READBACK(9), CLEANUP(10)
}

sealed class AdrenoSubmission {
    data class MarkerVerified(val chipId: UInt, val timestamp: UInt) : AdrenoSubmission()
    data class Failed(val stage: SubmissionStage, val osError: Int?) : AdrenoSubmission()
}

internal fun decodeSubmission(info: IntArray): AdrenoSubmission {
    if (info[0] == 0) {
        check(info[1] == 0 && info[2] != 0)
        return AdrenoSubmission.MarkerVerified(info[2].toUInt(), info[3].toUInt())
    }
    val stage = SubmissionStage.entries.firstOrNull { it.code == info[0] }
        ?: error("Unknown GPU submission stage")
    return AdrenoSubmission.Failed(stage, info[1].takeIf { it != 0 })
}

internal fun decodeProbe(info: IntArray, bytes: ByteArray): AdrenoProbe {
    val access = when (info[0]) {
        1 -> AdrenoAccess.UNSUPPORTED_PLATFORM
        2 -> AdrenoAccess.MISSING
        3 -> AdrenoAccess.DENIED
        4 -> AdrenoAccess.OPEN_FAILED
        5 -> AdrenoAccess.UNVERIFIED
        else -> error("Unknown GPU probe status")
    }
    val identity = if (access == AdrenoAccess.UNVERIFIED) {
        val version = if (info[4] == 0) {
            KgslVersion(info[7].toUInt(), info[8].toUInt(), info[9].toUInt(), info[10].toUInt())
        } else null
        KgslIdentity(
            info[5].toUInt().takeIf { info[3] == 0 }, info[6].toUInt().takeIf { info[3] == 0 },
            version, info[3].takeIf { it != 0 }, info[4].takeIf { it != 0 }
        )
    } else null
    return AdrenoProbe(access, info[1].takeIf { it != 0 },
                       bytes.decodeToString(0, info[2]).ifEmpty { null }, identity)
}

sealed class Event(val id: Long) {
    class Ready(val sha256: String, val elapsedUs: Long) : Event(0)
    class Text(id: Long, val text: String) : Event(id)
    class Finished(id: Long, val generated: Int, val promptTokens: Int, val ended: Boolean,
                   val elapsedUs: Long, val firstTokenUs: Long?) : Event(id)
    class Cancelled(id: Long, val elapsedUs: Long) : Event(id)
    class Calibrated(id: Long, val splitDecode: Boolean, val multiToken: Boolean,
                     val compared: Int, val promptTokens: Int, val elapsedUs: Long) : Event(id)
    class Failed(id: Long, val message: String, val elapsedUs: Long) : Event(id)
}

private object Native {
    init { System.loadLibrary("ml2_jni") }
    external fun probeAdreno(info: IntArray, label: ByteArray): Int
    external fun checkAdrenoSubmission(info: IntArray): Int
    external fun open(path: ByteArray, context: Int, threads: Int, batch: Int,
                      thermal: Int, saver: Int): Long
    external fun calibrate(handle: Long, id: Long, mode: Int, limit: Int, text: ByteArray): Int
    external fun setCondition(handle: Long, thermal: Int, saver: Int): Int
    external fun preparePrefix(handle: Long, id: Long, mode: Int, text: ByteArray,
                               path: ByteArray): Int
    external fun setPrefixReuse(handle: Long, enabled: Boolean): Int
    external fun conversation(handle: Long, id: Long, action: Int, limit: Int, text: ByteArray): Int
    external fun submit(handle: Long, id: Long, mode: Int, limit: Int, text: ByteArray): Int
    external fun poll(handle: Long, info: LongArray, payload: ByteArray): Int
    external fun awaitEvent(handle: Long, timeoutMs: Int, info: LongArray, payload: ByteArray): Int
    external fun cancel(handle: Long, id: Long): Int
    external fun trim(handle: Long): Int
    external fun close(handle: Long): Int
}

// Preserve up to three bytes of an unfinished code point between native events.
internal class Utf8Stream {
    private val decoder = Charsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPLACE)
    private val input = ByteBuffer.allocate(4096 + 3)
    private val output = CharBuffer.allocate(4096 + 3)

    fun push(piece: ByteArray, length: Int, end: Boolean = false): String {
        input.put(piece, 0, length).flip()
        output.clear()
        check(decoder.decode(input, output, end).isUnderflow)
        input.compact()
        if (end) check(decoder.flush(output).isUnderflow)
        return output.flip().toString()
    }
}

private fun checkStatus(code: Int) {
    when (code) {
        0 -> Unit
        2 -> error("ML2 session busy")
        3 -> throw IllegalArgumentException("Invalid ML2 options or input")
        4 -> error("ML2 session closed")
        else -> error("ML2 native error $code")
    }
}

/** A single streaming session. Poll from one consumer and close off the UI thread. */
class Ml2Model private constructor(private var handle: Long, val settings: ModelSettings) : AutoCloseable {
    private val info = LongArray(8)
    private val bytes = ByteArray(4096)
    private var decoder = Utf8Stream()
    private var lastId = 0L
    private var ready = false
    private var trailing: Event.Finished? = null

    companion object {
        /** Optional caller-context diagnostic. No GPU commands or change to CPU routing. */
        @JvmStatic fun probeAdreno(): AdrenoProbe {
            val info = IntArray(11)
            val bytes = ByteArray(96)
            checkStatus(Native.probeAdreno(info, bytes))
            return decodeProbe(info, bytes)
        }

        /** Explicit, blocking KGSL marker check. Run on a worker. Leaves inference unchanged. */
        @JvmStatic fun checkAdrenoSubmission(): AdrenoSubmission {
            val info = IntArray(4)
            checkStatus(Native.checkAdrenoSubmission(info))
            return decodeSubmission(info)
        }

        /** Start a load. Poll for Ready, Failed or Cancelled with ID 0. */
        @JvmStatic @JvmOverloads fun open(path: String, settings: ModelSettings = ModelSettings(),
                                          condition: DeviceCondition? = null): Ml2Model {
            val h = Native.open(path.encodeToByteArray(), settings.context, settings.threads,
                                settings.batch, condition?.thermal ?: -1, condition?.saver ?: -1)
            if (h < 0) checkStatus((-h).toInt())
            check(h > 0)
            try {
                return Ml2Model(h, settings)
            } catch (failure: Throwable) {
                Native.close(h)
                throw failure
            }
        }
    }

    /** One request at a time. Returns its ID for cancellation and event correlation. */
    @Synchronized fun submit(prompt: String, mode: Mode = Mode.COMPLETE,
                             limit: Int = settings.outputLimit): Long {
        check(ready && handle != 0L && lastId < Long.MAX_VALUE) { "Session unavailable or busy" }
        val id = lastId + 1
        decoder = Utf8Stream()
        checkStatus(Native.submit(handle, id, mode.code, limit, prompt.encodeToByteArray()))
        lastId = id
        ready = false
        return id
    }

    /** Opt-in and slow: reruns the prompt many times. Ends with Event.Calibrated. */
    @Synchronized fun calibrate(prompt: String, mode: Mode = Mode.COMPLETE, limit: Int = 8): Long {
        check(ready && handle != 0L && lastId < Long.MAX_VALUE) { "Session unavailable or busy" }
        val id = lastId + 1
        checkStatus(Native.calibrate(handle, id, mode.code, limit, prompt.encodeToByteArray()))
        lastId = id
        ready = false
        return id
    }

    /**
     * Make a shared prompt start ready, such as a system prompt, so later prompts
     * that begin with it skip it. The state is read from [path] or computed and
     * written there. It contains the text, so keep it in the app's private files.
     * Ends like a request. `Finished.promptTokens` is what later prompts can skip.
     */
    @Synchronized fun preparePrefix(shared: String, path: String, mode: Mode = Mode.CHAT): Long {
        check(ready && handle != 0L && lastId < Long.MAX_VALUE) { "Session unavailable or busy" }
        val id = lastId + 1
        checkStatus(Native.preparePrefix(handle, id, mode.code, shared.encodeToByteArray(),
                                         path.encodeToByteArray()))
        lastId = id
        ready = false
        return id
    }

    /**
     * Start a multi-turn chat with an empty transcript. Starting again discards
     * the old transcript. Ends with Event.Finished and no text. Turns need an open chat.
     */
    @Synchronized fun beginConversation(): Long = conversationJob(ConversationAction.BEGIN, 1, ByteArray(0))

    /** Discard the transcript and its saved state. Ends with Event.Finished and no text. */
    @Synchronized fun endConversation(): Long = conversationJob(ConversationAction.END, 1, ByteArray(0))

    /**
     * Send [message] as the next user turn of the open chat. Text streams like a
     * request. The reply joins the transcript only if the turn finishes. A cancelled
     * or failed turn leaves the transcript as it was. A turn that would not fit the
     * context fails, and begin again to start over.
     */
    @Synchronized fun sendTurn(message: String, limit: Int = settings.outputLimit): Long =
        conversationJob(ConversationAction.TURN, limit, message.encodeToByteArray())

    private fun conversationJob(action: ConversationAction, limit: Int, text: ByteArray): Long {
        check(ready && handle != 0L && lastId < Long.MAX_VALUE) { "Session unavailable or busy" }
        val id = lastId + 1
        decoder = Utf8Stream()
        checkStatus(Native.conversation(handle, id, action.code, limit, text))
        lastId = id
        ready = false
        return id
    }

    /** Applies from the next request. It can only lower the width chosen at open. */
    @Synchronized fun setCondition(condition: DeviceCondition) =
        checkStatus(Native.setCondition(handle, condition.thermal, condition.saver))

    /** Off by default. Applies from the next request. Holds memory until trim or close. */
    @Synchronized fun setPrefixReuse(enabled: Boolean) =
        checkStatus(Native.setPrefixReuse(handle, enabled))

    /** Nonblocking. Null means no complete text or lifecycle event is available yet. */
    @Synchronized fun poll(): Event? {
        check(handle != 0L) { "ML2 session closed" }
        takeTrailing()?.let { return it }
        return decode(Native.poll(handle, info, bytes))
    }

    /**
     * Waits up to [timeoutMs] for the next event. Null means the wait timed out, or
     * that [cancel] woke it before an event: call again. The session lock is not held
     * while waiting, so [cancel], [trim] and [close] still run. One consumer thread.
     */
    fun awaitEvent(timeoutMs: Int): Event? {
        val h = synchronized(this) {
            check(handle != 0L) { "ML2 session closed" }
            takeTrailing()?.let { return it }
            handle
        }
        val code = Native.awaitEvent(h, timeoutMs.coerceAtLeast(0), info, bytes)
        return synchronized(this) { decode(code) }
    }

    private fun takeTrailing(): Event? = trailing?.also {
        trailing = null
        ready = true
    }

    private fun decode(code: Int): Event? {
        if (code == 1) return null
        checkStatus(code)
        val id = info[0]
        check(id == lastId) { "Mismatched ML2 request ID" }
        val length = info[2].toInt()
        val elapsed = info[6]
        return when (info[1].toInt()) {
            1 -> Event.Ready(bytes.decodeToString(0, length), elapsed).also { ready = true }
            2 -> decoder.push(bytes, length).takeIf { it.isNotEmpty() }?.let { Event.Text(id, it) }
            3 -> {
                val terminal = Event.Finished(id, info[3].toInt(), info[4].toInt(), info[5] == 1L,
                                              elapsed, info[7].takeIf { it > 0 })
                val tail = decoder.push(bytes, 0, true)
                if (tail.isEmpty()) {
                    ready = true
                    terminal
                } else {
                    trailing = terminal
                    Event.Text(id, tail)
                }
            }
            4 -> Event.Cancelled(id, elapsed).also { ready = id != 0L }
            5 -> Event.Failed(id, bytes.decodeToString(0, length), elapsed).also { ready = id != 0L }
            6 -> Event.Calibrated(id, bytes[0] != 0.toByte(), bytes[1] != 0.toByte(),
                                  info[3].toInt(), info[4].toInt(), elapsed).also { ready = true }
            else -> error("Unknown ML2 event")
        }
    }

    /** Cancel load ID 0 or an active generation. Drain to its terminal event before retry. */
    @Synchronized fun cancel(id: Long) = checkStatus(Native.cancel(handle, id))

    @Synchronized fun trim() = checkStatus(Native.trim(handle))

    @Synchronized override fun close() {
        if (handle != 0L) {
            val owned = handle
            handle = 0
            checkStatus(Native.close(owned))
        }
    }
}
