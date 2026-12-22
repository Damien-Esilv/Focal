// Runs one model with DirectML on WARP (the software GPU of Windows) and on the CPU, then compares the results.
// Usage: directml_check model.onnx input.f32 dim0 dim1 dim2 dim3
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <DirectML.h>
#include <onnxruntime_cxx_api.h>
#include <dml_provider_factory.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
using Microsoft::WRL::ComPtr;

static void check(HRESULT hr, const char* what) {
    if (FAILED(hr)) { std::printf("%s failed: 0x%08lX\n", what, hr); std::exit(3); }
}

static std::vector<std::vector<float>> run(Ort::Env& env, const wchar_t* path, Ort::SessionOptions& so,
                                           std::vector<float>& input, const std::vector<int64_t>& shape, const char* label) {
    Ort::Session session(env, path, so);
    Ort::AllocatorWithDefaultOptions alloc;
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto value = Ort::Value::CreateTensor<float>(mem, input.data(), input.size(), shape.data(), shape.size());
    auto in_name = session.GetInputNameAllocated(0, alloc);
    const char* in_names[] = {in_name.get()};
    std::vector<Ort::AllocatedStringPtr> held;
    std::vector<const char*> out_names;
    for (size_t i = 0; i < session.GetOutputCount(); i++) {
        held.push_back(session.GetOutputNameAllocated(i, alloc));
        out_names.push_back(held.back().get());
    }
    std::vector<std::vector<float>> results;
    for (int pass = 0; pass < 3; pass++) {  // Focal keeps the session for thousands of photos
        auto start = std::chrono::steady_clock::now();
        auto outs = session.Run(Ort::RunOptions{nullptr}, in_names, &value, 1, out_names.data(), out_names.size());
        results.clear();
        for (auto& o : outs) {
            const float* p = o.GetTensorData<float>();
            results.emplace_back(p, p + o.GetTensorTypeAndShapeInfo().GetElementCount());
        }
        std::printf("  %s pass %d: %.0f ms\n", label, pass + 1,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    return results;
}

int wmain(int argc, wchar_t** argv) {
    if (argc != 7) return 2;
    try {
        std::vector<int64_t> shape;
        size_t count = 1;
        for (int i = 3; i < 7; i++) { shape.push_back(_wtoi64(argv[i])); count *= static_cast<size_t>(shape.back()); }
        std::vector<float> input(count);
        std::ifstream file(argv[2], std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(input.data()), count * sizeof(float))) { std::puts("bad input"); return 2; }

        ComPtr<IDXGIFactory4> factory;
        check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");
        ComPtr<IDXGIAdapter1> warp;
        check(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)), "EnumWarpAdapter");
        ComPtr<ID3D12Device> device;
        check(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device)), "D3D12CreateDevice");
        D3D12_COMMAND_QUEUE_DESC desc = {};
        desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        desc.Flags = D3D12_COMMAND_QUEUE_FLAG_DISABLE_GPU_TIMEOUT;
        ComPtr<ID3D12CommandQueue> queue;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "CreateCommandQueue");
        ComPtr<IDMLDevice> dml;
        check(DMLCreateDevice(device.Get(), DML_CREATE_DEVICE_FLAG_NONE, IID_PPV_ARGS(&dml)), "DMLCreateDevice");

        Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "focal");
        std::printf("onnxruntime %s\n", OrtGetApiBase()->GetVersionString());
        Ort::SessionOptions gpu;  // same options as build_session_options() in core/hardware.py
        gpu.DisableMemPattern();
        gpu.SetExecutionMode(ORT_SEQUENTIAL);
        gpu.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
        const OrtDmlApi* api = nullptr;
        Ort::ThrowOnError(Ort::GetApi().GetExecutionProviderApi("DML", ORT_API_VERSION, reinterpret_cast<const void**>(&api)));
        Ort::ThrowOnError(api->SessionOptionsAppendExecutionProvider_DML1(gpu, dml.Get(), queue.Get()));
        Ort::SessionOptions cpu;
        auto got = run(env, argv[1], gpu, input, shape, "DirectML");
        auto want = run(env, argv[1], cpu, input, shape, "CPU");

        double worst = 1.0;
        for (size_t o = 0; o < want.size(); o++) {
            double dot = 0, a = 0, b = 0;
            for (size_t i = 0; i < want[o].size(); i++) {
                dot += double(got[o][i]) * want[o][i]; a += double(got[o][i]) * got[o][i]; b += double(want[o][i]) * want[o][i];
            }
            double cosine = b == 0 && a == 0 ? 1.0 : dot / std::sqrt(a * b);
            if (!(cosine >= worst)) worst = cosine;
        }
        std::printf("  %zu outputs, worst similarity with the CPU: %.6f\n", want.size(), worst);
        return worst > 0.999 ? 0 : 1;
    } catch (const Ort::Exception& e) {
        std::printf("onnxruntime error: %s\n", e.what());
        return 4;
    }
}
