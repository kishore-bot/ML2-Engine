#pragma once

#include <QnnInterface.h>
#include <HTP/QnnHtpCommon.h>
#include <System/QnnSystemInterface.h>

#include <cstdio>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ml2 {
inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

inline void check(Qnn_ErrorHandle_t status, const char* action) {
    if (status != QNN_SUCCESS)
        throw std::runtime_error(std::string(action) + " failed, QNN status " + std::to_string(status));
}

using HtpApi = QNN_INTERFACE_VER_TYPE;
using SystemApi = QNN_SYSTEM_INTERFACE_VER_TYPE;

inline const HtpApi& htp_api() {
    const QnnInterface_t** providers = nullptr;
    uint32_t count = 0;
    check(QnnInterface_getProviders(&providers, &count), "QnnInterface_getProviders");
    for (uint32_t i = 0; providers && i < count; ++i) {
        const auto* p = providers[i];
        if (!p || p->backendId != QNN_BACKEND_ID_HTP ||
            p->apiVersion.coreApiVersion.major != QNN_API_VERSION_MAJOR ||
            p->apiVersion.coreApiVersion.minor < QNN_API_VERSION_MINOR) continue;
        const auto& api = p->QNN_INTERFACE_VER_NAME;
        if (api.backendCreate && api.deviceCreate && api.contextCreateFromBinary &&
            api.graphRetrieve && api.graphExecute && api.contextFree &&
            api.deviceFree && api.backendFree) return api;
    }
    throw std::runtime_error("no compatible QNN HTP provider");
}

inline const SystemApi& system_api() {
    const QnnSystemInterface_t** providers = nullptr;
    uint32_t count = 0;
    check(QnnSystemInterface_getProviders(&providers, &count), "QnnSystemInterface_getProviders");
    for (uint32_t i = 0; providers && i < count; ++i) {
        const auto* p = providers[i];
        if (!p || p->systemApiVersion.major != QNN_SYSTEM_API_VERSION_MAJOR ||
            p->systemApiVersion.minor < QNN_SYSTEM_API_VERSION_MINOR) continue;
        const auto& api = p->QNN_SYSTEM_INTERFACE_VER_NAME;
        if (api.systemContextCreate && api.systemContextGetMetaData &&
            api.systemContextFree) return api;
    }
    throw std::runtime_error("no compatible QNN System provider");
}

class ContextFile {
public:
    explicit ContextFile(const char* path) {
        int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        require(fd >= 0, "cannot open context");
        struct stat st{};
        if (!fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0) {
            size = static_cast<size_t>(st.st_size);
            data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        }
        close(fd);
        require(data != MAP_FAILED, "expected a readable, nonempty context binary");
    }
    ~ContextFile() { munmap(data, size); }
    ContextFile(const ContextFile&) = delete;
    ContextFile& operator=(const ContextFile&) = delete;
    void* data = MAP_FAILED;
    size_t size = 0;
};

// Tensor descriptors borrow pointer fields from System metadata. The mapping and
// metadata stay alive for the entire lifetime of graph execution.
class Session {
    ContextFile binary;
    const SystemApi& sys = system_api();
    const HtpApi& api = htp_api();
    QnnSystemContext_Handle_t metadata{};
    Qnn_BackendHandle_t backend{};
    Qnn_DeviceHandle_t device{};
    Qnn_ContextHandle_t context{};

public:
    explicit Session(const char* path) : binary(path) {}
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    const QnnSystemContext_BinaryInfo_t& inspect() {
        const QnnSystemContext_BinaryInfo_t* info = nullptr;
        check(sys.systemContextCreate(&metadata), "systemContextCreate");
        require(metadata, "missing metadata handle");
        check(sys.systemContextGetMetaData(metadata, binary.data, binary.size, &info),
              "systemContextGetMetaData");
        require(info, "missing context metadata");
        return *info;
    }

    Qnn_GraphHandle_t load(const char* name) {
        check(api.backendCreate(nullptr, nullptr, &backend), "backendCreate");
        require(backend, "missing HTP backend");
        check(api.deviceCreate(nullptr, nullptr, &device), "deviceCreate");
        require(device, "missing HTP device");
        check(api.contextCreateFromBinary(backend, device, nullptr, binary.data,
                                          binary.size, &context, nullptr),
              "contextCreateFromBinary");
        require(context, "missing HTP context");
        Qnn_GraphHandle_t graph{};
        check(api.graphRetrieve(context, name, &graph), "graphRetrieve");
        require(graph, "missing HTP graph");
        return graph;
    }

    void execute(Qnn_GraphHandle_t graph, const Qnn_Tensor_t* inputs, uint32_t ni,
                 Qnn_Tensor_t* outputs, uint32_t no) {
        check(api.graphExecute(graph, inputs, ni, outputs, no, nullptr, nullptr), "graphExecute");
    }

    bool release() noexcept {
        bool ok = true;
        if (context) ok &= api.contextFree(context, nullptr) == QNN_SUCCESS;
        if (device) ok &= api.deviceFree(device) == QNN_SUCCESS;
        if (backend) ok &= api.backendFree(backend) == QNN_SUCCESS;
        if (metadata) ok &= sys.systemContextFree(metadata) == QNN_SUCCESS;
        context = nullptr;
        device = nullptr;
        backend = nullptr;
        metadata = nullptr;
        return ok;
    }
    ~Session() {
        if (!release()) std::fputs("HTP session cleanup failed\n", stderr);
    }
};

struct Graph {
    const char* name;
    uint32_t ni, no;
    const Qnn_Tensor_t* inputs;
    const Qnn_Tensor_t* outputs;
};

template<class T>
Graph graph_view(const T& g) {
    require(g.graphName && *g.graphName, "missing graph name");
    return {g.graphName, g.numGraphInputs, g.numGraphOutputs, g.graphInputs, g.graphOutputs};
}

inline Graph graph_view(const QnnSystemContext_GraphInfo_t& g) {
    switch (g.version) {
        case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1: return graph_view(g.graphInfoV1);
        case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2: return graph_view(g.graphInfoV2);
        case QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3: return graph_view(g.graphInfoV3);
        default: throw std::runtime_error("unsupported QNN graph metadata version");
    }
}

template<class T, class F>
void visit_graphs(const T& b, F visit) {
    require(b.backendId == QNN_BACKEND_ID_HTP, "context was not compiled for HTP");
    require(b.graphs && b.numGraphs && b.numGraphs <= 4096, "invalid graph list");
    for (uint32_t i = 0; i < b.numGraphs; ++i) visit(graph_view(b.graphs[i]));
}

template<class F>
void graphs(const QnnSystemContext_BinaryInfo_t& b, F visit) {
    switch (b.version) {
        case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1: return visit_graphs(b.contextBinaryInfoV1, visit);
        case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2: return visit_graphs(b.contextBinaryInfoV2, visit);
        case QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3: return visit_graphs(b.contextBinaryInfoV3, visit);
        default: throw std::runtime_error("unsupported QNN binary metadata version");
    }
}
} // namespace ml2
