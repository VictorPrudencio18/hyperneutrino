#pragma once
#include "hyper_m1.h"
#include <stdint.h>
#include <string>

namespace hn {

struct M1MemSnapshot {
    uint64_t total_ram = 0;
    uint64_t phys_footprint = 0;
    uint64_t compressed = 0;
    uint64_t os_available = 0;
    uint64_t gpu_allocated = 0;
    uint64_t gpu_budget = 0;
    int32_t  pressure_level = 0; // 0=normal, 1=warn, 2=critical
};

class M1MemoryGovernor {
public:
    M1MemoryGovernor();
    ~M1MemoryGovernor();

    void query_hardware(char* chip_out, size_t chip_sz,
                        uint32_t& gpu_cores, uint32_t& p_cores, uint32_t& e_cores,
                        uint64_t& total_ram) const;

    M1MemSnapshot sample_memory() const;

    // Surgically advise MADV_WILLNEED ONLY on non-MoE core spans of neutrino-2-mac.weights
    // (~620 MB total: Attention + Side + LM Head + Codebooks), leaving the 4.12 GB MoE payloads
    // demand-paged so macOS never triggers a 13 GB swap storm on 8 GB M1 Macs!
    int surgical_advise_weights(const char* weights_path, const char* draft_path, bool quiet);

    // Run real Metal 4 micro-benchmark (memory bandwidth GB/s + FP16 ALU TFLOPS) on this Apple M1
    int run_hardware_probe(hn_hw_probe_t* out) const;

private:
    int     weights_fd_ = -1;
    void*   weights_map_ = nullptr;
    size_t  weights_sz_ = 0;
};

} // namespace hn
