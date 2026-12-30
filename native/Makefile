CXX        := clang++
ARCH_FLAGS ?= -mcpu=apple-m1
CXXFLAGS   := -O3 $(ARCH_FLAGS) -std=c++17 -fPIC -Wall -Wextra -Wno-unused-parameter -fvisibility=hidden
OBJFLAGS := $(CXXFLAGS) -fobjc-arc
LDFLAGS  := -shared -framework Metal -framework Foundation -framework Accelerate -framework IOKit

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/libhyper_neutrino_m1.dylib

CPP_SRCS  := neon_sampler.cpp suffix_engine.cpp m1_scheduler.cpp hyper_context.cpp
MM_SRCS   := m1_memory_governor.mm super_metal_v2.mm hyper_engine.mm

CPP_OBJS  := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(CPP_SRCS))
MM_OBJS   := $(patsubst %.mm,$(BUILD_DIR)/%.o,$(MM_SRCS))

.PHONY: all clean

all: $(TARGET)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/%.o: %.cpp hyper_m1.h neon_sampler.hpp suffix_engine.hpp m1_scheduler.hpp hyper_context.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: %.mm hyper_m1.h neon_sampler.hpp suffix_engine.hpp m1_scheduler.hpp m1_memory_governor.hpp hyper_context.hpp super_metal_v2.hpp | $(BUILD_DIR)
	$(CXX) $(OBJFLAGS) -c $< -o $@

$(TARGET): $(CPP_OBJS) $(MM_OBJS)
	$(CXX) $(LDFLAGS) -Wl,-exported_symbol,_hn_\* -o $@ $(CPP_OBJS) $(MM_OBJS)
	@ls -lh $@

clean:
	rm -rf $(BUILD_DIR)
