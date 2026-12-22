// tools/vision/vulkan/strata_vision_vk.cpp - strata-vision-vk: a picture reader speaking strata-vision's protocol, backed by llama.cpp's
// clip (mtmd's encoder) on ggml's Vulkan backend, for an AMD integrated GPU.  Derived from tools/vision/strata_vision_mtmd.cpp (the
// protocol) and tools/vision/own/oracle_encode.cpp (the clip-level encode, which needs no text model: the pinned llama.cpp cannot open
// Qwen4's vocabulary, and the marker tokenization is the only thing mtmd wanted the text model for).
//
//   strata-vision-vk --mmproj <mmproj.gguf> [--model <ignored>] [--cpu] [--device <GPU name part>] [--threads N] [--max-tokens N]
//                    [--min-tokens N] [--flash-attn on|off|auto] [--warmup]
//
// It reads on the PC's integrated GPU by default, so the run config needs no "gpu": true (which the server takes for an NVIDIA reader)
// and no extra arguments: --device picks another GPU by name, --cpu the processor; without an integrated GPU it reads on the processor,
// leaving a discrete card to the engine.  --gpu is accepted, as strata-vision's command line has it.  The server starts a reader that
// is not "gpu" with the first picture and stops it after two minutes without one; a warm-up encode before READY would only delay that
// first picture (11 s in place of 5.6 s on a 680M), so it is opt-in (--warmup), for a reader that is kept running.
//
// Resident: prints "READY <n_embd> mtmd vulkan", then per stdin line
//   ENC <image path> <output path>   ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   QUIT
// Output file: int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd} then float32 [n_tokens][n_embd] (one record: Qwen's dyn-size
// preprocessor gives one picture, no tiles).
#include "clip.h"
#include "clip-impl.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "mtmd-image.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

void quiet_log(ggml_log_level level, const char* text, void*) {
    static const bool verbose = std::getenv("STRATA_VK_VERBOSE") != nullptr;   // STRATA_VK_VERBOSE=1: ggml's INFO lines too (device enumeration)
    if (verbose || level >= GGML_LOG_LEVEL_WARN) std::fputs(text, stderr);
}

bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

struct encoded {
    int n = 0, nx = 0, ny = 0;
    std::vector<float> v;
};

// decode -> preprocess (mtmd's dyn-size preprocessor, the one mtmd_tokenize uses for Qwen) -> clip_image_encode
bool encode_u8(clip_ctx* ctx, const mtmd_image_preprocessor& pre, int threads, int n_embd, const clip_image_u8& u8, encoded& e,
               std::string& err) {
    mtmd_image_preproc_out out = pre.preprocess(u8);
    if (out.has_overview() || out.entries.size() != 1) { err = "the preprocessor split the picture (" + std::to_string(out.entries.size()) + " entries)"; return false; }
    const clip_image_f32* p = &out.entries[0];
    e.n = clip_n_output_tokens(ctx, p);
    e.nx = clip_n_output_tokens_x(ctx, p);
    e.ny = clip_n_output_tokens_y(ctx, p);
    e.v.assign((size_t) e.n * n_embd, 0.0f);
    if (!clip_image_encode(ctx, threads, p, e.v)) { err = "the vision encoder failed"; return false; }
    if (e.v.size() != (size_t) e.n * n_embd) { err = "the encoder returned " + std::to_string(e.v.size()) + " values for " + std::to_string(e.n) + " tokens"; return false; }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj, model, device_name;
    bool gpu = true, warmup = false;
    int threads = 0, max_tokens = 0, min_tokens = 0;
    clip_flash_attn_type fa = CLIP_FLASH_ATTN_TYPE_AUTO;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = next();
        else if (a == "--model") model = next();   // accepted for compatibility with strata-vision's command line; not opened
        else if (a == "--gpu") gpu = true;
        else if (a == "--cpu") gpu = false;
        else if (a == "--warmup") warmup = true;
        else if (a == "--no-warmup") warmup = false;
        else if (a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") min_tokens = std::atoi(next().c_str());
        else if (a == "--flash-attn") {
            const std::string v = next();
            fa = v == "on" ? CLIP_FLASH_ATTN_TYPE_ENABLED : v == "off" ? CLIP_FLASH_ATTN_TYPE_DISABLED : CLIP_FLASH_ATTN_TYPE_AUTO;
        }
        else if (a == "--device") device_name = next();   // a substring of the GPU's name, e.g. "Radeon": the PC's other GPUs are never touched
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (mmproj.empty()) {
        std::fprintf(stderr, "usage: strata-vision-vk --mmproj <mmproj.gguf> [--model <ignored>] [--cpu] [--device <GPU name part>] [--threads N] "
                             "[--max-tokens N] [--min-tokens N] [--flash-attn on|off|auto] [--warmup]\n");
        return 2;
    }
    if (threads <= 0) threads = std::max(1u, std::thread::hardware_concurrency() / 2);
    // 32-bit shaders unless the environment says otherwise: with ggml's FP16 ones a Radeon 680M (no BF16) drifts on photos, some token rows
    // down to a cosine of 0.4 against the CPU's; in 32 bits it reads them as the CPU does (0.9996 on average, 0.96 at worst), as fast.
    setenv("GGML_VK_DISABLE_F16", "1", 0);
    ggml_log_set(quiet_log, nullptr);
    mtmd_helper_log_set(quiet_log, nullptr);

    const auto load_t0 = std::chrono::steady_clock::now();
    clip_context_params cp{};
    cp.device = nullptr;
    if (gpu) {
        // the GPU named with --device (the first whose description contains the text), else the integrated one: clip would take the
        // first discrete GPU, the engine's card on a PC that has one.  (GGML_VK_VISIBLE_DEVICES counts in the Vulkan loader's order,
        // which varies; llvmpipe, Mesa's software renderer, is a CPU device in ggml and never chosen.)
        std::string seen;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            const enum ggml_backend_dev_type t = ggml_backend_dev_type(d);
            if (t != GGML_BACKEND_DEVICE_TYPE_GPU && t != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
            const std::string desc = ggml_backend_dev_description(d);
            seen += (seen.empty() ? "" : ", ") + desc;
            if (device_name.empty() ? t == GGML_BACKEND_DEVICE_TYPE_IGPU : desc.find(device_name) != std::string::npos) { cp.device = d; break; }
        }
        if (!cp.device && !device_name.empty()) {
            std::printf("ERR no GPU named like \"%s\" (GPUs: %s)\n", device_name.c_str(), seen.c_str());
            std::fflush(stdout);
            return 1;
        }
        if (!cp.device) {
            std::fprintf(stderr, "strata-vision-vk: no integrated GPU (GPUs: %s): reading on the CPU\n", seen.empty() ? "none" : seen.c_str());
            gpu = false;
        } else {
            std::fprintf(stderr, "strata-vision-vk: GPU %s (%s)\n", ggml_backend_dev_description(cp.device), ggml_backend_dev_name(cp.device));
        }
    }
    cp.use_gpu = gpu;
    cp.flash_attn_type = fa;
    cp.image_min_tokens = min_tokens > 0 ? min_tokens : -1;
    cp.image_max_tokens = max_tokens > 0 ? max_tokens : -1;
    cp.warmup = false;   // our own warm-up below, at the token cap
    clip_init_result r = clip_init(mmproj.c_str(), cp);
    if (!r.ctx_v) { std::printf("ERR cannot load the vision encoder %s\n", mmproj.c_str()); std::fflush(stdout); return 1; }
    clip_ctx* ctx = r.ctx_v;
    if (r.ctx_a) clip_free(r.ctx_a);
    if (r.ctx_gen_a) clip_free(r.ctx_gen_a);
    const int n_embd = clip_n_mmproj_embd(ctx);
    std::unique_ptr<mtmd_image_preprocessor> pre;
    if (clip_get_projector_type(ctx) == PROJECTOR_TYPE_MINICPMV4_6) pre = std::make_unique<mtmd_image_preprocessor_minicpmv>(ctx);
    else pre = std::make_unique<mtmd_image_preprocessor_dyn_size>(ctx);
    std::fprintf(stderr, "strata-vision-vk: %s loaded in %.1f s, %s, %d threads\n", mmproj.c_str(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - load_t0).count(), gpu ? "on the GPU" : "on the CPU", threads);

    if (gpu && warmup) {
        // the largest picture first: Vulkan compiles its pipelines and ggml allocates its work buffers now, not at the first real picture
        const auto warm_t0 = std::chrono::steady_clock::now();
        const int side = 2048;
        clip_image_u8 u8;
        u8.set_size({side, side}, false);
        u8.cpy_buf(std::vector<uint8_t>((size_t) side * side * 3, 128));
        encoded e;
        std::string err;
        if (encode_u8(ctx, *pre, threads, n_embd, u8, e, err))
            std::fprintf(stderr, "strata-vision-vk: warmed up at %d image tokens (%dx%d) in %.1f s\n", e.n, e.nx, e.ny,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - warm_t0).count());
        else std::fprintf(stderr, "strata-vision-vk: warm-up failed: %s\n", err.c_str());
    }
    std::printf("READY %d mtmd%s\n", n_embd, gpu ? " vulkan" : "");
    std::fflush(stdout);

    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        std::string img, out;
        if (!parse_enc(line, img, out)) { std::printf("ERR expected: ENC <image> <output>\n"); std::fflush(stdout); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        std::string err;
        encoded e;
        {
            mtmd_helper_bitmap_wrapper bw = mtmd_helper_bitmap_init_from_file(nullptr, img.c_str(), false, mtmd_helper_init_opt_default());
            if (!bw.bitmap) { std::printf("ERR cannot read the image %s\n", img.c_str()); std::fflush(stdout); continue; }
            clip_image_u8 u8;
            u8.set_size({(int) mtmd_bitmap_get_nx(bw.bitmap), (int) mtmd_bitmap_get_ny(bw.bitmap)}, false);
            u8.cpy_buf(std::vector<uint8_t>(mtmd_bitmap_get_data(bw.bitmap), mtmd_bitmap_get_data(bw.bitmap) + mtmd_bitmap_get_n_bytes(bw.bitmap)));
            mtmd_bitmap_free(bw.bitmap);
            if (bw.video_ctx) mtmd_helper_video_free(bw.video_ctx);
            encode_u8(ctx, *pre, threads, n_embd, u8, e, err);
        }
        if (err.empty()) {
            FILE* f = std::fopen(out.c_str(), "wb");
            if (!f) err = "cannot write " + out;
            else {
                const int32_t hdr[5] = {0x31455653, e.n, e.nx, e.ny, n_embd};
                const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 && std::fwrite(e.v.data(), sizeof(float), e.v.size(), f) == e.v.size();
                std::fclose(f);
                if (!ok) err = "short write to " + out;
                else {
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    std::printf("OK %d %d %d %.0f\n", e.n, e.nx, e.ny, ms);
                }
            }
        }
        if (!err.empty()) std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
    }
    clip_free(ctx);
    return 0;
}
