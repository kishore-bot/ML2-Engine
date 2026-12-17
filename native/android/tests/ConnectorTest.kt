package dev.ml2

private fun Ml2Model.next(): Event {
    val start = System.nanoTime()
    while (true) {
        poll()?.let { return it }
        check(System.nanoTime() - start < 60_000_000_000L) { "Native poll timed out" }
        Thread.sleep(2)
    }
}

private fun Ml2Model.complete(prompt: String): String {
    val id = submit(prompt)
    val text = StringBuilder()
    while (true) {
        when (val event = next()) {
            is Event.Text -> text.append(event.text)
            is Event.Finished -> {
                check(event.id == id)
                return text.toString()
            }
            else -> error("Unexpected ${event.javaClass.simpleName}")
        }
    }
}

fun main(args: Array<String>) {
    val prompt = "Café repairs start on 4 June."
    val sample = "Hello 🌿 中文 café".encodeToByteArray()
    for (i in 0..sample.size) {
        val stream = Utf8Stream()
        val text = stream.push(sample, i) + stream.push(sample.copyOfRange(i, sample.size), sample.size - i, true)
        check(text == sample.decodeToString())
    }
    check(Utf8Stream().push(byteArrayOf(0xf0.toByte()), 1, true) == "�")
    check(runCatching { ModelSettings(outputLimit = 0) }.isFailure)
    check(runCatching { ModelSettings(batch = -1) }.isFailure)
    check(runCatching { DeviceCondition(thermalStatus = 7) }.isFailure)
    val fields = intArrayOf(5, 0, 3, 0, 0, 1, 0x81000001u.toInt(), 3, 14, 3, 1)
    val label = "GPU".encodeToByteArray()
    check(decodeProbe(fields, label) == AdrenoProbe(AdrenoAccess.UNVERIFIED, null, "GPU",
        KgslIdentity(1u, 0x81000001u, KgslVersion(3u, 14u, 3u, 1u), null, null)))
    fields[3] = 13
    check(decodeProbe(fields, label).identity ==
        KgslIdentity(null, null, KgslVersion(3u, 14u, 3u, 1u), 13, null))
    fields[0] = 3
    fields[1] = 13
    check(decodeProbe(fields, label) == AdrenoProbe(AdrenoAccess.DENIED, 13, "GPU"))
    check(decodeSubmission(intArrayOf(0, 0, 0x81000001u.toInt(), -1)) ==
        AdrenoSubmission.MarkerVerified(0x81000001u, UInt.MAX_VALUE))
    check(decodeSubmission(intArrayOf(8, 110, 0, 0)) ==
        AdrenoSubmission.Failed(SubmissionStage.WAIT, 110))
    check(decodeSubmission(intArrayOf(9, 0, 0, 0)) ==
        AdrenoSubmission.Failed(SubmissionStage.READBACK, null))
    check(runCatching { decodeSubmission(intArrayOf(99, 0, 0, 0)) }.isFailure)
    check(runCatching { decodeSubmission(IntArray(4)) }.isFailure)
    if (args.isEmpty()) return
    check(Ml2Model.probeAdreno() == AdrenoProbe(AdrenoAccess.UNSUPPORTED_PLATFORM, null, null))
    check(Ml2Model.checkAdrenoSubmission() ==
        AdrenoSubmission.Failed(SubmissionStage.UNSUPPORTED_PLATFORM, null))

    val path = args.single()
    val settings = ModelSettings(threads = 2, context = 512, batch = 8, outputLimit = 12)
    check(runCatching { Ml2Model.open(path, settings.copy(batch = 513)).close() }.isFailure)
    Ml2Model.open("/nonexistent/model.gguf", settings).use {
        check(it.next() is Event.Failed)
        check(runCatching { it.submit(prompt) }.isFailure)
    }
    Ml2Model.open(path, settings).use {
        it.cancel(0)
        check(it.next() is Event.Cancelled)
    }
    val model = Ml2Model.open(path, settings)
    model.use {
        check(runCatching { it.submit(prompt) }.isFailure)
        check((it.next() as Event.Ready).sha256.length == 64)
        val cancelId = it.submit(" dog".repeat(180))
        check(runCatching { it.submit(prompt) }.isFailure)
        it.cancel(cancelId)
        check(it.next() is Event.Cancelled)
        it.trim()
        for (mode in listOf(Mode.COMPLETE, Mode.CHAT)) {
            val limit = if (mode == Mode.COMPLETE) 12 else 16
            val id = if (mode == Mode.COMPLETE) it.submit(prompt) else it.submit(prompt, mode, limit)
            check(id > cancelId)
            val text = StringBuilder()
            while (true) {
                val event = it.next()
                check(event.id == id)
                when (event) {
                    is Event.Text -> text.append(event.text)
                    is Event.Finished -> {
                        check(event.elapsedUs > 0 && event.firstTokenUs != null)
                        check(event.promptTokens > 0 && event.generated in 1..limit)
                        check(event.ended || event.generated == limit)
                        break
                    }
                    is Event.Failed -> error(event.message)
                    else -> error("Unexpected ${event.javaClass.simpleName}")
                }
            }
            check(text.isNotEmpty())
            println(text)
        }
    }
    model.close()
    check(runCatching { model.submit(prompt) }.isFailure)
    check(runCatching { model.setPrefixReuse(true) }.isFailure)
    Ml2Model.open(path, settings).use {
        check(it.next() is Event.Ready)
        // Longer than one batch, so the second request has a prefix to skip.
        val long = "$prompt ".repeat(8)
        val cold = it.complete(long)
        it.setPrefixReuse(true)
        check(it.complete(long) == cold)
        check(it.complete(long) == cold)
        it.setPrefixReuse(false)
        check(it.complete(long) == cold)
    }
    Ml2Model.open(path, settings, DeviceCondition(thermalStatus = 3)).use {
        check(it.next() is Event.Failed)
    }
    Ml2Model.open(path, settings, DeviceCondition(thermalStatus = 0)).use {
        check(it.next() is Event.Ready)
        val id = it.calibrate(prompt, limit = 4)
        val report = it.next() as Event.Calibrated
        check(report.id == id && report.compared > 0 && report.promptTokens > 0)
        it.setCondition(DeviceCondition(thermalStatus = 4))
        it.submit(prompt)
        check(it.next() is Event.Failed)
    }
}
