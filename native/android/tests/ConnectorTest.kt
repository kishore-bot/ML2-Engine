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
    // One stream serves requests that end one after the other, also without text.
    val reused = Utf8Stream()
    for (i in 0 until 3) {
        check(reused.push(sample, sample.size, true) == sample.decodeToString())
        check(reused.push(sample, 0, true) == "")
    }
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
    // SamplingParams defaults and range validation
    val defaultSampling = SamplingParams()
    check(defaultSampling.temperature == 0f && defaultSampling.topK == 0 && defaultSampling.topP == 1f)
    check(defaultSampling.minP == 0f && defaultSampling.repeatPenalty == 1f && defaultSampling.repeatLastN == 64 && defaultSampling.seed == 0L)
    check(defaultSampling.floats().contentEquals(floatArrayOf(0f, 1f, 0f, 1f)))
    check(defaultSampling.ints().contentEquals(intArrayOf(0, 64)))
    check(runCatching { SamplingParams(temperature = -0.1f) }.isFailure)
    check(runCatching { SamplingParams(temperature = Float.NaN) }.isFailure)
    check(runCatching { SamplingParams(temperature = Float.POSITIVE_INFINITY) }.isFailure)
    check(runCatching { SamplingParams(topK = -1) }.isFailure)
    check(runCatching { SamplingParams(topP = 0f) }.isFailure)
    check(runCatching { SamplingParams(topP = 1.01f) }.isFailure)
    check(runCatching { SamplingParams(topP = Float.NaN) }.isFailure)
    check(runCatching { SamplingParams(minP = -0.01f) }.isFailure)
    check(runCatching { SamplingParams(minP = 1.01f) }.isFailure)
    check(runCatching { SamplingParams(repeatPenalty = 0f) }.isFailure)
    check(runCatching { SamplingParams(repeatPenalty = Float.POSITIVE_INFINITY) }.isFailure)
    check(runCatching { SamplingParams(repeatLastN = -1) }.isFailure)
    // RequestOptions defaults and validation
    val defaultOpts = RequestOptions()
    check(defaultOpts.parseSpecial && defaultOpts.addBos && defaultOpts.stopStrings.isEmpty())
    check(defaultOpts.grammar == null && defaultOpts.sampling == null && !defaultOpts.logprobs)
    check(defaultOpts.prefixSlot == 0 && !defaultOpts.noSpec)
    check(MAX_PREFIX_SLOTS == 4)
    check(runCatching { RequestOptions(prefixSlot = -1) }.isFailure)
    check(runCatching { RequestOptions(prefixSlot = MAX_PREFIX_SLOTS) }.isFailure)
    check(runCatching { RequestOptions(stopStrings = listOf("")) }.isFailure)
    check(runCatching { RequestOptions(stopStrings = List(33) { "x" }) }.isFailure)
    check(runCatching { RequestOptions(stopStrings = listOf("a".repeat(257))) }.isFailure)
    check(RequestOptions(stopStrings = List(32) { "x" }, prefixSlot = MAX_PREFIX_SLOTS - 1).stopStrings.size == 32)
    // Request flag packing matching ML2_REQ_* in include/ml2.h
    check(requestFlags(defaultOpts) == 0)
    check(requestFlags(RequestOptions(parseSpecial = false)) == (1 shl 0))
    check(requestFlags(RequestOptions(addBos = false)) == (1 shl 1))
    check(requestFlags(RequestOptions(logprobs = true)) == (1 shl 2))
    check(requestFlags(RequestOptions(noSpec = true)) == (1 shl 3))
    check(requestFlags(RequestOptions(parseSpecial = false, addBos = false, logprobs = true, noSpec = true)) == 0b1111)
    // Event.Text default and logprob fields
    val plainText = Event.Text(1L, "hi")
    check(plainText.id == 1L && plainText.text == "hi" && plainText.tokenId == null && plainText.logprob == null)
    val lpText = Event.Text(2L, "hi", 42, -0.5f)
    check(lpText.id == 2L && lpText.text == "hi" && lpText.tokenId == 42 && lpText.logprob == -0.5f)
    // decodeV2 coverage
    val payload = ByteArray(4096)
    val hiBytes = "hi".encodeToByteArray()
    hiBytes.copyInto(payload)
    val (evNoLp, trNoLp) = decodeV2(
        longArrayOf(7L, 2L, hiBytes.size.toLong(), 0L, 0L, 0L, 100L, 0L, 42L, 0L, 0L),
        payload, Utf8Stream()
    )
    check(trNoLp == null && evNoLp is Event.Text && evNoLp.text == "hi" && evNoLp.tokenId == null && evNoLp.logprob == null)
    val expectedLp = -1.25f
    val (evLp, trLp) = decodeV2(
        longArrayOf(7L, 2L, hiBytes.size.toLong(), 0L, 0L, 0L, 100L, 0L, 99L, 1L, expectedLp.toRawBits().toUInt().toLong()),
        payload, Utf8Stream()
    )
    check(trLp == null && evLp is Event.Text && evLp.text == "hi" && evLp.tokenId == 99 && evLp.logprob == expectedLp)
    payload[0] = 0xc3.toByte()
    val (evPartialNoLp, _) = decodeV2(
        longArrayOf(7L, 2L, 1L, 0L, 0L, 0L, 100L, 0L, 0L, 0L, 0L),
        payload, Utf8Stream()
    )
    check(evPartialNoLp == null)
    val partialStream = Utf8Stream()
    val (evEmptyChunkLp, _) = decodeV2(
        longArrayOf(7L, 2L, 1L, 0L, 0L, 0L, 100L, 0L, 77L, 1L, (-0.25f).toRawBits().toUInt().toLong()),
        payload, partialStream
    )
    check(evEmptyChunkLp is Event.Text && evEmptyChunkLp.text == "" && evEmptyChunkLp.tokenId == 77 && evEmptyChunkLp.logprob == -0.25f)
    val (evTail, trTail) = decodeV2(
        longArrayOf(7L, 3L, 0L, 5L, 3L, 1L, 250L, 50L, 0L, 0L, 0L),
        payload, partialStream
    )
    // The character that never got its second byte.
    check(evTail is Event.Text && evTail.text == "\uFFFD" && trTail is Event.Finished && trTail.generated == 5 && trTail.promptTokens == 3 && trTail.ended && trTail.firstTokenUs == 50L)
    val (evCleanFin, trCleanFin) = decodeV2(
        longArrayOf(7L, 3L, 0L, 5L, 3L, 0L, 250L, 0L, 0L, 0L, 0L),
        payload, Utf8Stream()
    )
    check(trCleanFin == null && evCleanFin is Event.Finished && !evCleanFin.ended && evCleanFin.firstTokenUs == null)
    val endedStream = Utf8Stream()
    for (id in 1L..3L) {
        val (end, tail) = decodeV2(
            longArrayOf(id, 3L, 0L, 0L, 16L, 1L, 250L, 0L, 0L, 0L, 0L), payload, endedStream
        )
        check(tail == null && end is Event.Finished && end.id == id && end.promptTokens == 16)
    }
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
        // Prepared after finished requests, one after the other.
        for (slot in 0 until 2) {
            val file = java.io.File.createTempFile("ml2-prefix", null)
            try {
                val id = it.preparePrefix(long, file.path, slot, Mode.COMPLETE)
                val end = it.next()
                check(end is Event.Finished && end.id == id) { "Prefix ended with $end" }
            } finally {
                file.delete()
            }
        }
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
