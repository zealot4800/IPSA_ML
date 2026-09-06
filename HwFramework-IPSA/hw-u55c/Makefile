TARGET ?= hw_emu
PLATFORM ?= /opt/xilinx/platforms/xilinx_u55c_gen3x16_xdma_3_202210_1/xilinx_u55c_gen3x16_xdma_3_202210_1.xpfm
KERNEL := ipsa_dataplane
STREAM_KERNEL := ipsa_stream_dataplane
SOURCE_KERNEL := packet_source
SINK_KERNEL := packet_sink
BUILD_DIR := build/$(TARGET)
XCLBIN := $(BUILD_DIR)/$(KERNEL).xclbin
XO := $(BUILD_DIR)/$(KERNEL).xo
STREAM_XCLBIN := $(BUILD_DIR)/$(STREAM_KERNEL).xclbin
STREAM_XO := $(BUILD_DIR)/$(STREAM_KERNEL).xo
SOURCE_XO := $(BUILD_DIR)/$(SOURCE_KERNEL).xo
SINK_XO := $(BUILD_DIR)/$(SINK_KERNEL).xo
STREAM_SYSTEM_XCLBIN := $(BUILD_DIR)/stream_system.xclbin
HOST := $(BUILD_DIR)/host
STREAM_HOST := $(BUILD_DIR)/stream_host

CXXFLAGS += -std=c++17 -O2 -I$(XILINX_XRT)/include
LDFLAGS += -L$(XILINX_XRT)/lib -lxrt_coreutil -pthread

.PHONY: all host stream_host kernel stream_kernel stream_system run run_stream clean

all: $(XCLBIN) host

kernel: $(XCLBIN)

stream_kernel: $(STREAM_XCLBIN)

stream_system: $(STREAM_SYSTEM_XCLBIN)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(XO): src/kernel.cpp src/dataplane.hpp | $(BUILD_DIR)
	v++ -c -t $(TARGET) --platform $(PLATFORM) -k $(KERNEL) -I src -o $@ $<

$(XCLBIN): $(XO)
	v++ -l -t $(TARGET) --platform $(PLATFORM) -o $@ $<

$(STREAM_XO): src/stream_kernel.cpp src/stream_dataplane.hpp src/model_config.hpp | $(BUILD_DIR)
	v++ -c -t $(TARGET) --platform $(PLATFORM) -k $(STREAM_KERNEL) -I src -o $@ $<

$(STREAM_XCLBIN): $(STREAM_XO)
	v++ -l -t $(TARGET) --platform $(PLATFORM) -o $@ $<

$(SOURCE_XO): src/stream_io_kernels.cpp src/stream_dataplane.hpp | $(BUILD_DIR)
	v++ -c -t $(TARGET) --platform $(PLATFORM) -k $(SOURCE_KERNEL) -I src -o $@ $<

$(SINK_XO): src/stream_io_kernels.cpp src/stream_dataplane.hpp | $(BUILD_DIR)
	v++ -c -t $(TARGET) --platform $(PLATFORM) -k $(SINK_KERNEL) -I src -o $@ $<

$(STREAM_SYSTEM_XCLBIN): $(SOURCE_XO) $(STREAM_XO) $(SINK_XO) connectivity/stream_system.cfg
	v++ -l -t $(TARGET) --platform $(PLATFORM) --config connectivity/stream_system.cfg -o $@ $(SOURCE_XO) $(STREAM_XO) $(SINK_XO)

host: $(HOST)

$(HOST): host/host.cpp | $(BUILD_DIR)
	g++ $(CXXFLAGS) -o $@ $< $(LDFLAGS)

stream_host: $(STREAM_HOST)

$(STREAM_HOST): host/stream_host.cpp src/model_config.hpp | $(BUILD_DIR)
	g++ $(CXXFLAGS) -o $@ $< $(LDFLAGS)

run: all
	XCL_EMULATION_MODE=$(TARGET) $(HOST) $(XCLBIN)

run_stream: $(STREAM_SYSTEM_XCLBIN) $(STREAM_HOST)
	XCL_EMULATION_MODE=$(TARGET) $(STREAM_HOST) $(STREAM_SYSTEM_XCLBIN)

clean:
	rm -rf build .Xil _x *.log *.jou xcd.log
