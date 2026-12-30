#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include "m1_memory_governor.hpp"

#include <mach/mach.h>
#include <mach/task_info.h>
#include <mach/vm_statistics.h>
#include <sys/sysctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>

namespace hn {

M1MemoryGovernor::M1MemoryGovernor() {}

M1MemoryGovernor::~M1MemoryGovernor() {
    if (weights_map_ && weights_map_ != MAP_FAILED) {
        munmap(weights_map_, weights_sz_);
    }
    if (weights_fd_ >= 0) {
        close(weights_fd_);
    }
}

void M1MemoryGovernor::query_hardware(char* chip_out, size_t chip_sz,
                                      uint32_t& gpu_cores, uint32_t& p_cores, uint32_t& e_cores,
                                      uint64_t& total_ram) const {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev && chip_out && chip_sz > 0) {
            snprintf(chip_out, chip_sz, "%s", dev.name.UTF8String);
        } else if (chip_out && chip_sz > 0) {
            snprintf(chip_out, chip_sz, "Apple Silicon");
        }
    }
    size_t sz = sizeof(uint64_t);
    total_ram = 0;
    sysctlbyname("hw.memsize", &total_ram, &sz, nullptr, 0);

    uint32_t v = 0; sz = sizeof(uint32_t);
    p_cores = (sysctlbyname("hw.perflevel0.physicalcpu", &v, &sz, nullptr, 0) == 0) ? v : 4;
    sz = sizeof(uint32_t);
    e_cores = (sysctlbyname("hw.perflevel1.physicalcpu", &v, &sz, nullptr, 0) == 0) ? v : 4;

    // Query exact GPU core count directly via IOKit AGXAccelerator (zero-fork!), fallback to hw.model table
    gpu_cores = 0;
    {
        io_iterator_t iter = 0;
        CFMutableDictionaryRef match = IOServiceMatching("AGXAccelerator");
        if (match && IOServiceGetMatchingServices(kIOMainPortDefault, match, &iter) == KERN_SUCCESS) {
            io_object_t svc = IOIteratorNext(iter);
            if (svc) {
                CFTypeRef prop = IORegistryEntryCreateCFProperty(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
                if (prop) {
                    if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
                        int32_t cores = 0;
                        if (CFNumberGetValue((CFNumberRef)prop, kCFNumberSInt32Type, &cores) && cores > 0) {
                            gpu_cores = static_cast<uint32_t>(cores);
                        }
                    }
                    CFRelease(prop);
                }
                IOObjectRelease(svc);
            }
            IOObjectRelease(iter);
        }
    }
    if (gpu_cores == 0) {
        char model[64] = {0};
        sz = sizeof(model) - 1;
        sysctlbyname("hw.model", model, &sz, nullptr, 0);
        gpu_cores = (std::strstr(model, "MacBookAir10,1") != nullptr) ? 7 : 8;
    }
}

M1MemSnapshot M1MemoryGovernor::sample_memory() const {
    M1MemSnapshot snap;
    size_t sz = sizeof(uint64_t);
    sysctlbyname("hw.memsize", &snap.total_ram, &sz, nullptr, 0);

    task_vm_info_data_t vm_info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm_info, &count) == KERN_SUCCESS) {
        snap.phys_footprint = vm_info.phys_footprint;
        snap.compressed = vm_info.compressed;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev) {
            snap.gpu_allocated = static_cast<uint64_t>(dev.currentAllocatedSize);
            snap.gpu_budget = static_cast<uint64_t>(dev.recommendedMaxWorkingSetSize);
        }
    }

    // Compute live available memory & pressure level using host vm_statistics64
    vm_statistics64_data_t hvm;
    mach_msg_type_number_t hcount = HOST_VM_INFO64_COUNT;
    vm_size_t page_sz = 16384;
    host_page_size(mach_host_self(), &page_sz);
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&hvm, &hcount) == KERN_SUCCESS) {
        uint64_t free_bytes = (static_cast<uint64_t>(hvm.free_count) +
                               static_cast<uint64_t>(hvm.speculative_count) +
                               static_cast<uint64_t>(hvm.purgeable_count)) * page_sz;
        uint64_t avail_bytes = free_bytes + static_cast<uint64_t>(hvm.inactive_count) * page_sz;
        snap.os_available = avail_bytes;
        uint64_t comp_bytes = static_cast<uint64_t>(hvm.compressor_page_count) * page_sz;
        double avail_frac = (snap.total_ram > 0) ? (double)avail_bytes / (double)snap.total_ram : 0.2;
        double comp_frac  = (snap.total_ram > 0) ? (double)comp_bytes  / (double)snap.total_ram : 0.0;
        if (avail_frac < 0.03 && comp_frac > 0.45) {
            snap.pressure_level = 2; // truly critical (macOS reclaimable < 3% & compressor > 45%)
        } else if (avail_frac < 0.07 && comp_frac > 0.30) {
            snap.pressure_level = 1; // warn
        } else {
            snap.pressure_level = 0; // normal
        }
    }
    return snap;
}

int M1MemoryGovernor::surgical_advise_weights(const char* weights_path, const char* draft_path, bool quiet) {
    if (!weights_path) return -1;
    // Parse FV51MAC1 JSON header and selectively hint MADV_WILLNEED ONLY on:
    //   - Attention / Side / Codebooks / LM Head (~620 MB)
    //   - NEVER touching the 4,091 MB MoE expert payloads (gu_pay, dn_pay)!
    int fd = open(weights_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); return -1; }

    char magic[8];
    uint64_t jlen = 0;
    if (pread(fd, magic, 8, 0) != 8 || std::memcmp(magic, "FV51MAC1", 8) != 0 ||
        pread(fd, &jlen, 8, 8) != 8 || jlen == 0 || jlen > 16 * 1024 * 1024) {
        close(fd);
        return -1;
    }

    std::string jstr(jlen, '\0');
    if (pread(fd, &jstr[0], jlen, 16) != (ssize_t)jlen) {
        close(fd);
        return -1;
    }

    // Use Foundation NSJSONSerialization (already linked, zero extra deps!)
    uint64_t advised_core_bytes = 0;
    uint64_t skipped_moe_bytes = 0;
    @autoreleasepool {
        NSData* jdata = [NSData dataWithBytesNoCopy:(void*)jstr.data() length:jstr.size() freeWhenDone:NO];
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:jdata options:0 error:nil];
        NSArray* entries = root[@"entries"];
        if (entries) {
            // mmap read-only briefly just to issue page-aligned madvise hints into unified OS page cache
            void* mp = mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
            if (mp != MAP_FAILED) {
                const size_t ps = 16384;
                // Keep macOS default clustered page-in active; only pin-hint tiny hot metadata (< 64 MB)

                for (NSDictionary* e in entries) {
                    NSString* name = e[@"name"];
                    uint64_t off = [e[@"offset"] unsignedLongLongValue];
                    uint64_t nb  = [e[@"nbytes"] unsignedLongLongValue];
                    if (!name || nb == 0) continue;
                    // Warm ONLY real tiny hot metadata in Neutrino-2 (<= 48 MB total: MoE dequant alphas,
                    // attention/head scales, norms/rotations, routers, side projections, vocab LUTs).
                    // NEVER pre-fault 4.78 GB of heavy .pay / tail_p / q3_q / q4_q weight payloads!
                    bool is_heavy = ([name containsString:@".pay"] ||
                                     [name containsString:@"_pay"] ||
                                     [name containsString:@"tail_p"] ||
                                     [name containsString:@"q3_q"] ||
                                     [name containsString:@"q4_q"]);
                    if (!is_heavy && (
                        [name containsString:@"moe.gu_al"] ||
                        [name containsString:@"moe.dn_al"] ||
                        [name hasSuffix:@".sc"] ||
                        [name containsString:@".sg."] ||
                        [name containsString:@".Q."] ||
                        [name containsString:@"gate.weight"] ||
                        [name containsString:@"inv_perm"] ||
                        [name containsString:@"row_of_tok"] ||
                        [name containsString:@"norm"])) {
                        uint64_t p_start = (off / ps) * ps;
                        uint64_t p_end   = ((off + nb + ps - 1) / ps) * ps;
                        if (p_end <= (uint64_t)st.st_size && p_end > p_start && (advised_core_bytes + nb) <= 48ULL * 1024 * 1024) {
                            madvise((uint8_t*)mp + p_start, (size_t)(p_end - p_start), MADV_WILLNEED);
                            advised_core_bytes += nb;
                            continue;
                        }
                    }
                    skipped_moe_bytes += nb;
                }
                munmap(mp, (size_t)st.st_size);
            }
        }
    }
    close(fd);

    // Keep draft head demand-paged on 8 GB M1 (do not pre-fault 138 MB before Metal residency)
    (void)draft_path;

    if (!quiet) {
        fprintf(stderr, "[HyperNeutrino-M1] Surgical madvise: warmed %.1f MB hot core (Attn/Side/Head/LUT), kept %.1f MB cold MoE+Embed demand-paged\n",
                advised_core_bytes / 1e6, skipped_moe_bytes / 1e6);
    }
    return 0;
}

int M1MemoryGovernor::run_hardware_probe(hn_hw_probe_t* out) const {
    if (!out) return -1;
    std::memset(out, 0, sizeof(*out));
    query_hardware(out->device_name, sizeof(out->device_name),
                   out->gpu_cores, out->cpu_p_cores, out->cpu_e_cores, out->total_ram_bytes);

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -1;
        out->recommended_working_set_bytes = (uint64_t)dev.recommendedMaxWorkingSetSize;
        out->max_buffer_bytes = (uint64_t)dev.maxBufferLength;
        out->max_threadgroup_mem_bytes = (uint64_t)dev.maxThreadgroupMemoryLength;

        NSString* src = @R"(
            #include <metal_stdlib>
            using namespace metal;
            // 128-bit coalesced streaming bandwidth kernel (saturates M1 LPDDR4X)
            kernel void bw_copy(device const uint4* src [[buffer(0)]],
                                device uint4* dst [[buffer(1)]],
                                uint gid [[thread_position_in_grid]]) {
                uint4 v0 = src[gid * 4 + 0];
                uint4 v1 = src[gid * 4 + 1];
                uint4 v2 = src[gid * 4 + 2];
                uint4 v3 = src[gid * 4 + 3];
                dst[gid * 4 + 0] = v0;
                dst[gid * 4 + 1] = v1;
                dst[gid * 4 + 2] = v2;
                dst[gid * 4 + 3] = v3;
            }
            // Dual-issue independent half4 FMA throughput probe (measures Apple M1 peak FP16 ALU without folding)
            kernel void fp16_fma(device const half4* in [[buffer(0)]],
                                 device half4* out [[buffer(1)]],
                                 constant uint& iters [[buffer(2)]],
                                 uint gid [[thread_position_in_grid]]) {
                half4 a0 = in[gid & 1023u];
                half4 a1 = in[(gid + 3u) & 1023u];
                half4 b0 = in[(gid + 7u) & 1023u];
                half4 b1 = in[(gid + 13u) & 1023u];
                half4 c0 = a0, c1 = a1, c2 = b0, c3 = b1;
                half4 c4 = a0 + b0, c5 = a1 + b1, c6 = a0 - b1, c7 = a1 - b0;
                for (uint i = 0; i < iters; ++i) {
                    c0 = fma(a0, b0, c0);
                    c1 = fma(a0, b1, c1);
                    c2 = fma(a1, b0, c2);
                    c3 = fma(a1, b1, c3);
                    c4 = fma(b0, a0, c4);
                    c5 = fma(b1, a1, c5);
                    c6 = fma(b0, a1, c6);
                    c7 = fma(b1, a0, c7);
                }
                out[gid] = (c0 + c1 + c2 + c3) + (c4 + c5 + c6 + c7);
            }
        )";
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) return -2;
        id<MTLComputePipelineState> pso_bw  = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"bw_copy"] error:&err];
        id<MTLComputePipelineState> pso_fma = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fp16_fma"] error:&err];
        id<MTLCommandQueue> q = [dev newCommandQueue];

        // 1. Bandwidth test: 64 MB read + 64 MB write = 128 MB per dispatch
        const size_t N_BYTES = 64 * 1024 * 1024;
        id<MTLBuffer> b_src = [dev newBufferWithLength:N_BYTES options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_dst = [dev newBufferWithLength:N_BYTES options:MTLResourceStorageModeShared];
        std::memset(b_src.contents, 0x5A, N_BYTES);
        std::memset(b_dst.contents, 0x00, N_BYTES);

        const NSUInteger n_threads = N_BYTES / (4 * 16); // each thread copies 64B (4 x uint4)
        auto run_bw = [&]() -> double {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_bw];
            [enc setBuffer:b_src offset:0 atIndex:0];
            [enc setBuffer:b_dst offset:0 atIndex:1];
            [enc dispatchThreads:MTLSizeMake(n_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return cb.GPUEndTime - cb.GPUStartTime;
        };
        run_bw(); // warmup
        double best_bw_s = 1e9;
        for (int i = 0; i < 6; ++i) best_bw_s = std::min(best_bw_s, run_bw());
        out->measured_mem_bw_gbps = (2.0 * (double)N_BYTES / 1e9) / std::max(best_bw_s, 1e-9);

        // 2. FP16 TFLOPS test: 262,144 threads * 1024 iters * 4 half4 FMAs * 8 FLOPs = 8.59 GFLOPs
        const NSUInteger fma_threads = 262144;
        const uint32_t fma_iters = 1024;
        id<MTLBuffer> b_in  = [dev newBufferWithLength:1024 * 8 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_out = [dev newBufferWithLength:fma_threads * 8 options:MTLResourceStorageModeShared];
        uint16_t* pin = (uint16_t*)b_in.contents;
        for (int i = 0; i < 1024 * 4; ++i) pin[i] = (i & 1) ? 0x3bf0 : 0x3c08; // ~0.99 and ~1.01 in f16
        auto run_fma = [&]() -> double {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso_fma];
            [enc setBuffer:b_in offset:0 atIndex:0];
            [enc setBuffer:b_out offset:0 atIndex:1];
            [enc setBytes:&fma_iters length:sizeof(fma_iters) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(fma_threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return cb.GPUEndTime - cb.GPUStartTime;
        };
        run_fma(); // warmup
        double best_fma_s = 1e9;
        for (int i = 0; i < 5; ++i) best_fma_s = std::min(best_fma_s, run_fma());
        double flops = (double)fma_threads * (double)fma_iters * 8.0 * 8.0;
        out->measured_fp16_tflops = (flops / 1e12) / std::max(best_fma_s, 1e-9);
    }
    return 0;
}

} // namespace hn
