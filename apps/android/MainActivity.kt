package dev.ml2.sample

import android.app.Activity
import android.content.Intent
import android.content.res.Configuration
import android.os.Bundle
import android.system.Os
import android.util.Log
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import dev.ml2.Event
import dev.ml2.Ml2Model
import dev.ml2.Mode
import dev.ml2.ModelSettings
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors

/**
 * Minimal chat screen. One worker thread owns the model, so the screen never
 * waits for it. Intent extras start a logged test run, see README.md.
 */
class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private var model: Ml2Model? = null
    @Volatile private var closing = false
    // Longest block per wait, so a close from the screen is noticed promptly.
    private var waitMs = 100
    private lateinit var output: TextView
    private lateinit var ask: Button
    private lateinit var reset: Button
    // Set once the chat has an open conversation on the model. Timed runs never open one.
    private var chatOpen = false

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        output = TextView(this).apply { textSize = 16f; setTextIsSelectable(true) }
        val input = EditText(this).apply { hint = "Ask something" }
        ask = Button(this).apply {
            text = "Ask"
            isEnabled = false
            setOnClickListener {
                val question = input.text.toString().trim()
                if (question.isNotEmpty()) {
                    input.text.clear()
                    worker.execute { guarded { converse(question, 256) } }
                }
            }
        }
        reset = Button(this).apply {
            text = "New chat"
            isEnabled = false
            setOnClickListener { worker.execute { guarded { newChat() } } }
        }
        val buttons = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(ask, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            addView(reset, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        }
        val screen = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 32, 32, 32)
            addView(ScrollView(context).apply { addView(output) }, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
            addView(input, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
            addView(buttons, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
        }
        // The outer view takes the system bar insets, which would replace the padding.
        setContentView(FrameLayout(this).apply { fitsSystemWindows = true; addView(screen) })
        // Dark status bar icons on the light theme, light ones on the dark theme.
        val night = resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK
        val icons = if (night == Configuration.UI_MODE_NIGHT_YES) 0 else APPEARANCE_LIGHT_STATUS_BARS
        window.insetsController?.setSystemBarsAppearance(icons, APPEARANCE_LIGHT_STATUS_BARS)
        val request = intent
        worker.execute { guarded { start(request) } }
    }

    override fun onDestroy() {
        closing = true
        worker.execute { model?.close() }
        worker.shutdown()
        super.onDestroy()
    }

    private fun start(request: Intent) {
        val models = getExternalFilesDir(null) ?: filesDir
        // Engine settings are read once per process, before the library loads.
        request.getStringExtra("env")?.split(',')?.forEach {
            Os.setenv(it.substringBefore('='), it.substringAfter('='), true)
        }
        if (request.getBooleanExtra("log", false)) {
            // The engine writes its diagnostics to standard error, which apps discard.
            FileOutputStream(File(models, "engine.log")).use { Os.dup2(it.fd, 2) }
        }
        waitMs = request.getIntExtra("wait_ms", 100)
        val name = request.getStringExtra("model")
        val file = listOf(models, filesDir).flatMap { it.listFiles().orEmpty().toList() }
            .filter { it.extension == "gguf" }
            .firstOrNull { name == null || it.name == name }
        if (file == null) {
            show("No model found. Copy a GGUF file to\n$models\nand start the app again.\n")
            return
        }
        show("Loading ${file.name}\n")
        val settings = ModelSettings(threads = request.getIntExtra("threads", 0),
                                     context = request.getIntExtra("context", 2048))
        val opened = Ml2Model.open(file.path, settings)
        model = opened
        when (val event = next(opened)) {
            is Event.Ready -> report("ready model=${file.name} load_ms=${event.elapsedUs / 1000}")
            is Event.Failed -> error(event.message)
            else -> return
        }
        runOnUiThread { ask.isEnabled = true; reset.isEnabled = true }
        val repeat = request.getIntExtra("repeat", 0)
        if (repeat > 0) {
            for (run in 1..request.getIntExtra("runs", 1)) {
                answer(SENTENCE.repeat(repeat), Mode.COMPLETE, request.getIntExtra("limit", 64))
            }
            report("done")
        }
    }

    private fun answer(prompt: String, mode: Mode, limit: Int) {
        val session = model ?: return
        session.submit(prompt, mode, limit)
        stream(session)
    }

    /** One chat turn. The first turn after start or New chat opens the conversation. */
    private fun converse(question: String, limit: Int) {
        val session = model ?: return
        if (!chatOpen) {
            session.beginConversation()
            finish(session)
            chatOpen = true
        }
        show("\n> $question\n")
        session.sendTurn(question, limit)
        stream(session)
    }

    /** Discard the transcript. The next question starts from an empty chat. */
    private fun newChat() {
        val session = model ?: return
        runOnUiThread { output.text = "" }
        session.beginConversation()
        finish(session)
        chatOpen = true
        show("New chat\n")
    }

    /** Waits for the end of a conversation action. A failure stops the caller. */
    private fun finish(session: Ml2Model) {
        while (true) {
            when (val event = next(session)) {
                is Event.Finished, is Event.Cancelled -> return
                is Event.Failed -> error(event.message)
                else -> {}
            }
        }
    }

    /** Shows the reply to the request or turn just sent, then reports its metrics. */
    private fun stream(session: Ml2Model) {
        val reply = StringBuilder()
        while (true) {
            when (val event = next(session)) {
                is Event.Text -> { reply.append(event.text); show(event.text) }
                is Event.Finished -> {
                    val first = event.firstTokenUs ?: event.elapsedUs
                    val speed = if (event.generated > 1 && event.elapsedUs > first) {
                        "%.1f".format((event.generated - 1) * 1e6 / (event.elapsedUs - first))
                    } else "-"
                    report("finished prompt=${event.promptTokens} generated=${event.generated} " +
                        "first_ms=${first / 1000} tokens_per_s=$speed reply=%08x".format(reply.toString().hashCode()))
                    return
                }
                is Event.Failed -> error(event.message)
                else -> return
            }
        }
    }

    /** Waits for the next event. Closing the screen cancels the work in progress. */
    private fun next(session: Ml2Model): Event {
        while (true) {
            session.awaitEvent(waitMs)?.let { return it }
            if (closing) {
                session.close()
                model = null
                return Event.Cancelled(0, 0)
            }
        }
    }

    private fun guarded(work: () -> Unit) = try {
        if (closing) Unit else work()
    } catch (failure: Throwable) {
        report("failed ${failure.message}")
    }

    private fun report(line: String) {
        Log.i("ML2Sample", line)
        show("\n[$line]\n")
    }

    private fun show(text: String) = runOnUiThread { output.append(text) }

    private companion object {
        const val SENTENCE = "The keeper walked along the cliff path and counted the lamps in the harbour " +
            "before the storm arrived from the north. "
    }
}
