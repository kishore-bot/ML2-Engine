#pragma once

#include "qnn.hpp"

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace ml2 {
struct Format {
    const char* tag;
    uint32_t width;
    bool scaled = false;
};

inline Format format(Qnn_DataType_t type) {
    switch (type) {
        case QNN_DATATYPE_INT_8:   return {"i8", 1};
        case QNN_DATATYPE_UINT_8:  return {"u8", 1};
        case QNN_DATATYPE_INT_16:  return {"i16", 2};
        case QNN_DATATYPE_UINT_16: return {"u16", 2};
        case QNN_DATATYPE_INT_32:  return {"i32", 4};
        case QNN_DATATYPE_UINT_32: return {"u32", 4};
        case QNN_DATATYPE_INT_64:  return {"i64", 8};
        case QNN_DATATYPE_UINT_64: return {"u64", 8};
        case QNN_DATATYPE_FLOAT_16: return {"f16", 2};
        case QNN_DATATYPE_FLOAT_32: return {"f32", 4};
        case QNN_DATATYPE_SFIXED_POINT_8:  return {"sq8", 1, true};
        case QNN_DATATYPE_UFIXED_POINT_8:  return {"uq8", 1, true};
        case QNN_DATATYPE_SFIXED_POINT_16: return {"sq16", 2, true};
        case QNN_DATATYPE_UFIXED_POINT_16: return {"uq16", 2, true};
        default: throw std::runtime_error("unsupported tensor type");
    }
}

struct Slot {
    std::string file;
    uint32_t size{};
    std::unique_ptr<unsigned char[]> bytes;

    template<class T>
    void describe(const T& tensor, bool output, size_t index, size_t& remaining, bool quiet=false) {
        require(tensor.name && *tensor.name && tensor.type ==
                (output ? QNN_TENSOR_TYPE_APP_READ : QNN_TENSOR_TYPE_APP_WRITE),
                "expected named mandatory graph I/O");
        require(tensor.dataFormat == QNN_TENSOR_DATA_FORMAT_DENSE &&
                tensor.rank && tensor.rank <= 16 && tensor.dimensions, "expected dense ranked tensor");
        auto fmt = format(tensor.dataType);
        file = std::string(output ? "out_" : "in_") + std::to_string(index) + "." + fmt.tag + ".raw";
        size = fmt.width;
        std::string shape;
        for (uint32_t i = 0; i < tensor.rank; ++i) {
            if constexpr (requires { tensor.isDynamicDimensions; }) {
                require(!tensor.isDynamicDimensions || !tensor.isDynamicDimensions[i],
                        "dynamic dimensions unsupported");
            }
            auto d = tensor.dimensions[i];
            require(d && d <= remaining / size, "invalid size or total I/O exceeds 512 MiB");
            size *= d;
            if (i) shape += 'x';
            shape += std::to_string(d);
        }
        remaining -= size;
        if (!quiet) std::printf("%s name=%s shape=%s bytes=%u", file.c_str(), tensor.name, shape.c_str(), size);
        if (fmt.scaled) {
            const auto& q = tensor.quantizeParams;
            require(q.encodingDefinition == QNN_DEFINITION_DEFINED &&
                    q.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET &&
                    std::isfinite(q.scaleOffsetEncoding.scale) && q.scaleOffsetEncoding.scale > 0,
                    "expected per-tensor scale and offset");
            if (!quiet) std::printf(" scale=%.9g offset=%d", q.scaleOffsetEncoding.scale, q.scaleOffsetEncoding.offset);
        }
        if (!quiet) std::putchar('\n');
    }

    void read_from(const std::string& dir) {
        const auto path = dir + "/" + file;
        int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        require(fd >= 0, "missing input " + path);
        struct stat st{};
        size_t done = 0;
        if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size == size) {
            while (done < size) {
                auto n = read(fd, bytes.get() + done, size - done);
                if (n <= 0) break;
                done += static_cast<size_t>(n);
            }
        }
        close(fd);
        require(done == size, "unreadable input or wrong byte count for " + path);
    }
};

struct Bindings {
    std::vector<Qnn_Tensor_t> descriptors;
    std::vector<Slot> slots;

    Bindings(const Qnn_Tensor_t* src, uint32_t count, bool output, size_t& remaining, bool quiet=false) {
        require(src && count && count <= 1024, "invalid graph I/O list");
        descriptors.assign(src, src + count);
        slots.resize(count);
        for (size_t i = 0; i < count; ++i) {
            auto& t = descriptors[i];
            if (t.version == QNN_TENSOR_VERSION_1) slots[i].describe(t.v1, output, i, remaining, quiet);
            else if (t.version == QNN_TENSOR_VERSION_2) slots[i].describe(t.v2, output, i, remaining, quiet);
            else throw std::runtime_error("unsupported QNN tensor version");
        }
    }

    // A second graph may borrow a smaller view of an existing input buffer.
    // Its metadata stays independent. The owner outlives both graph invocations.
    void bind(const char* input_dir = nullptr, Slot* view = nullptr, const Slot* owner = nullptr) {
        require((!view && !owner) || (view && owner && !input_dir && owner->bytes &&
                owner->size >= view->size && view != owner), "invalid shared buffer");
        for (size_t i = 0; i < slots.size(); ++i) {
            auto& slot = slots[i];
            if (&slot != view)
                slot.bytes = std::make_unique<unsigned char[]>(slot.size);
            if (input_dir) slot.read_from(input_dir);
            auto attach = [&](auto& t) {
                t.memType = QNN_TENSORMEMTYPE_RAW;
                t.clientBuf = {&slot == view ? owner->bytes.get() : slot.bytes.get(), slot.size};
            };
            auto& t = descriptors[i];
            if (t.version == QNN_TENSOR_VERSION_1) attach(t.v1);
            else attach(t.v2);
        }
    }

    void save(const std::string& dir) const {
        std::vector<std::string> paths;
        for (const auto& slot : slots) paths.push_back(dir + "/" + slot.file);
        require(mkdir(dir.c_str(), 0700) == 0, "output directory must be new and writable");
        size_t created = 0;
        try {
            for (const auto& slot : slots) {
                int fd = open(paths[created].c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
                require(fd >= 0, "cannot create output");
                ++created;
                size_t done = 0;
                while (done < slot.size) {
                    auto n = write(fd, slot.bytes.get() + done, slot.size - done);
                    if (n <= 0) break;
                    done += static_cast<size_t>(n);
                }
                require(close(fd) == 0 && done == slot.size, "incomplete output write");
            }
        } catch (...) {
            while (created) unlink(paths[--created].c_str());
            rmdir(dir.c_str());
            throw;
        }
    }
};
} // namespace ml2
