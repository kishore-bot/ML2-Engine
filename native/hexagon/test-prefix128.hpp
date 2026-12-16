// Fake QNN executors model the export_kv.py chunk contract. No device required.
struct BulkFixture {
    Fixture one;
    Fixture bulk;
    bool transposed;
    explicit BulkFixture(bool layout, uint32_t n = 300)
        : one(layout, n), bulk(layout, n), transposed(layout) {
        auto change = [&](size_t i, Shape dims) {
            bulk.dims[i] = std::move(dims);
            bulk.tensors[i].v1.dimensions = bulk.dims[i].data();
        };
        change(0, {1, 128});
        change(3, layout ? Shape{60, 3, 64, n - 128} : Shape{60, n - 128, 3, 64});
        change(4, {128, vocab});
        // Delta axis order can differ from the cache order.
        change(5, layout ? Shape{60, 128, 3, 64} : Shape{60, 3, 64, 128});
    }
    template <class Test> void run(Test test) {
        one.run([&](Decoder& d, Bindings& in, Bindings& out) {
            size_t budget = 512u << 20;
            Qnn_Tensor_t inputs[] = {bulk.tensors[0], bulk.tensors[1], bulk.tensors[3]};
            Bindings bi(inputs, 3, false, budget, true);
            Bindings bo(bulk.tensors + 4, 2, true, budget, true);
            Prefix128 pf(d, bi, bo);
            assert(bi.descriptors[2].v1.clientBuf.data == in.slots[3].bytes.get());
            assert(bi.descriptors[2].v1.clientBuf.dataSize == bi.slots[2].size);
            test(pf, in, out, bi, bo);
        });
    }
};

inline void check_prefix(bool transposed, uint32_t length) {
    constexpr uint32_t capacity = 300;
    BulkFixture(transposed, capacity).run([&](Prefix128& pf, Bindings& in, Bindings& out,
                                             Bindings& bi, Bindings& bo) {
        Tensor cache(in, "past"), mask(in, "mask");
        Tensor ids(bi, "tokens"), position(bi, "position");
        Tensor id(in, "tokens"), at(in, "position");
        unsigned tokens = 0, switches = 0, calls = 0;
        auto index = [](bool layout, size_t slots, size_t t, size_t plane, size_t lane) {
            return layout ? (plane * width + lane) * slots + t
                          : (plane * slots + t) * width + lane;
        };
        auto value = [](size_t t, size_t plane, size_t lane) {
            return float(1 + t + 7 * plane + lane);
        };
        auto verify = [&](size_t slots) {
            for (size_t p = 0; p < planes; ++p)
                for (size_t t = 0; t < slots; ++t)
                    for (size_t lane : {0, 17, 191})
                        assert(cache.read(index(transposed, slots, t, p, lane)) ==
                               (t < tokens ? value(t, p, lane) : 0.f));
        };
        auto bulk = [&] {
            assert(!switches && position.get<uint32_t>(0) == tokens);
            verify(capacity - 128);
            for (size_t t = 0; t < 128; ++t) {
                assert(ids.get<uint32_t>(t) == tokens + t + 1);
                for (size_t p = 0; p < planes; ++p)
                    for (size_t lane = 0; lane < width; ++lane)
                        write(bo.slots[1], index(!transposed, 128, t, p, lane),
                              value(tokens + t, p, lane));
            }
            write(bo.slots[0], 2, 99.f);  // earlier row must not affect prediction
            write(bo.slots[0], 127 * vocab + 42, 5.f);
            write(bo.slots[0], 127 * vocab + 43, 5.f);
            tokens += 128;
        };
        auto activate = [&] {
            assert(!switches && tokens == length / 128 * 128);
            ++switches;
            verify(capacity - 1);
            for (size_t i = 0; i < capacity; ++i)
                assert(mask.read(i) == ((i < tokens || i == capacity - 1) ? 0 : -100));
        };
        auto single = [&] {
            assert(switches == 1 && at.get<uint32_t>(0) == tokens + calls);
            auto expected = tokens + calls < length ? tokens + calls + 1
                : (length == tokens && calls == 0 ? 42u : 99u);
            assert(id.get<uint32_t>(0) == expected);
            write(out.slots[0], 99, 4.f);
            ++calls;
        };
        Shape prompt(length);
        for (size_t i = 0; i < length; ++i) prompt[i] = i + 1;
        rejects([&] { pf.generate(prompt, capacity, {}, bulk, activate, single); });
        rejects([&] { pf.generate(prompt, 2, {vocab}, bulk, activate, single); });
        std::vector<StepAudit> trace;
        auto result = pf.generate(prompt, 2, {}, bulk, activate, single, &trace);
        assert(trace.size() == length + 1);
        for (uint32_t i = 0; i < length; ++i) {
            assert(trace[i].position == i && trace[i].input == prompt[i]);
            assert(trace[i].ar == (i < tokens ? 128 : 1));
            assert(trace[i].call_position == (i < tokens ? i / 128 * 128 : i));
            assert(trace[i].kv_hash == trace[i].delta_hash && trace[i].kv_clipped == 0);
            assert((trace[i].mask_hash == 0) == (i < tokens));
        }
        assert(!result.ended && result.ids == Shape({length % 128 ? 99u : 42u, 99u}));
        assert(switches == 1 && calls == length % 128 + 1);
        rejects([&] { pf.generate(prompt, 2, {}, bulk, activate, single); });
    });
}

// The reference intentionally disagrees at the first prediction. Both paths
// must still consume that ID, with identical canonical state after handoff.
inline void check_replay(bool layout, uint32_t length) {
    const Shape prompt(length, 5), targets{9, 7, 8};
    std::vector<StepAudit> one, mixed;
    auto scores = [](Bindings& out, size_t row) {
        write(out.slots[0], row * vocab + 7, 3.f);
        write(out.slots[0], row * vocab + 9, 2.f);
    };
    auto value = [](size_t pos) { return float(pos + 1) + 0.125f; };
    auto single = [&](Bindings& in, Bindings& out) {
        scores(out, 0);
        write(out.slots[1], width + 17, value(Tensor(in, "position").get<uint32_t>(0)));
    };
    Fixture(layout, 300).run([&](Decoder& d, Bindings& in, Bindings& out) {
        auto ids = prompt;
        ids.insert(ids.end(), targets.begin(), targets.end());
        one = compare(d, ids, length, [&] { single(in, out); });
    });
    BulkFixture(layout).run([&](Prefix128& pf, Bindings& in, Bindings& out,
                               Bindings& bi, Bindings& bo) {
        auto bulk = [&] {
            size_t pos = Tensor(bi, "position").get<uint32_t>(0);
            for (size_t row = 0; row < 128; ++row) {
                scores(bo, row);
                // Fixture exports the opposite order from the past tensor.
                auto index = layout ? (128 + row) * width + 17 : (width + 17) * 128 + row;
                write(bo.slots[1], index, value(pos + row));
            }
        };
        auto result = pf.generate(prompt, targets.size(), {}, bulk, [] {},
                                  [&] { single(in, out); }, &mixed, targets);
        assert(result.ids.empty() && !result.ended && result.elapsed >= result.ttft);
    });
    assert(one.size() == length + 2 && mixed.size() == one.size());
    for (size_t i = 0; i < one.size(); ++i) {
        const auto& a = one[i];
        const auto& b = mixed[i];
        assert(b.input == a.input && b.position == i && a.logits_hash == b.logits_hash);
        assert(b.best == 7 && b.second == 9 && b.best_score == 3.f && b.second_score == 2.f);
        assert(b.expected == a.expected && b.expected_score == a.expected_score);
        assert(b.delta_hash == a.delta_hash && b.kv_hash == a.kv_hash);
        assert(b.kv_max_error == 0.125 && b.max_error_plane == 1);
        if (b.ar == 1) assert(a.mask_hash == b.mask_hash);
    }
    assert(mixed[length - 1].expected == 9 && mixed[length].input == 9);
    assert(mixed[length - 1].expected_score == 2.f && mixed[length].ar == 1);
}

inline void test_prefix128() {
    for (bool layout : {false, true}) {
        for (uint32_t n : {127, 128, 129}) {
            check_prefix(layout, n);
            check_replay(layout, n);
        }
    }
    check_replay(true, 256);
    check_prefix(true, 256);
    check_prefix(false, 298);
    BulkFixture(false, 129).run([](Prefix128& pf, Bindings&, Bindings&, Bindings&, Bindings& out) {
        auto result = pf.generate(Shape(128, 1), 1, {7},
                [&] { write(out.slots[0], 127 * vocab + 7, 1.f); }, [] {}, [] { assert(false); });
        assert(result.ended && result.ids.empty());
    });
    for (unsigned mode = 0; mode < 3; ++mode) {
        BulkFixture(false).run([&](Prefix128& pf, Bindings& in, Bindings&, Bindings&, Bindings& out) {
            auto bad = [&] {
                if (mode == 0) write(out.slots[0], 0, NAN);
                else write(out.slots[1], planes * 128 * width - 1,
                           mode == 1 ? INFINITY : 40000.f);
            };
            rejects([&] { pf.generate(Shape(128, 1), 1, {}, bad, [] { assert(false); }, [] {}); });
            assert(Tensor(in, "past").read(0) == 0 && Tensor(in, "mask").read(0) == -100);
        });
    }
    BulkFixture mismatch(false);
    mismatch.bulk.tensors[3].v1.quantizeParams.scaleOffsetEncoding.scale = 1.f;
    rejects([&] { mismatch.run([](auto&...) {}); });
    BulkFixture wrong_context(false);
    wrong_context.bulk.dims[3][1] -= 1;
    rejects([&] { wrong_context.run([](auto&...) {}); });
    BulkFixture bad_name(true);
    bad_name.bulk.tensors[0].v1.name = "mask";
    rejects([&] { bad_name.run([](auto&...) {}); });
    std::puts("PASS AR128 and AR1 replay, 127/128/129, consecutive chunks, both layouts, "
              "last slot, EOS and failures");
}
