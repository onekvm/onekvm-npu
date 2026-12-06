# Host build and tests. Device packages are built by onekvm-distro (OE).
CXX ?= g++
CXXFLAGS ?= -O2 -g -Wall -Wextra -Werror
CFLAGS ?= -O2 -g -Wall -Wextra -Werror
override CXXFLAGS += -std=c++17 -Iinclude -fvisibility=hidden
B := build

ORT ?= local-docs/ort/onnxruntime-linux-x64-1.31.1

all: $(B)/onekvm-npu-mock.so $(B)/conformance $(B)/onekvm-npud $(B)/onekvm-npu

cpu: $(B)/onekvm-npu-cpu.so

# CVI backend: CVI_INC/CVI_LIB point at an installed cviruntime.
cvi: $(B)/onekvm-npu-cvi.so

$(B)/onekvm-npu-cvi.so: backends/cvi/cvi_backend.cpp include/onekvm/npu_backend_v1.h | $(B)
	$(CXX) $(CXXFLAGS) $(CVI_INC) -fPIC -shared -o $@ $< $(CVI_LIB) -lcviruntime $(LDFLAGS)

# AX630C on the open driver in osdrv-ax620e (kernel/npu); no vendor library.
# AXNPU_INC holds onekvm/ax630c_npu.h (the driver's user interface).
AXNPU_INC ?= ../osdrv-ax620e/include/uapi
ax: $(B)/onekvm-npu-ax.so

$(B)/onekvm-npu-ax.so: backends/ax/ax_backend.cpp include/onekvm/npu_backend_v1.h $(AXNPU_INC)/onekvm/ax630c_npu.h | $(B)
	$(CXX) $(CXXFLAGS) -I$(AXNPU_INC) -fPIC -shared -o $@ $< $(LDFLAGS)

$(B)/ax_fake_device.so: tests/ax_fake_device.c | $(B)
	$(CC) -O1 -Wall -Werror -I$(AXNPU_INC) -fPIC -shared -o $@ $< -ldl

# RV1106 (PicoKVM) on the open onekvm_rknpu driver; no vendor library.
# Models come from tools/rknpu-compile; tests run against an emulated NPU.
RKNPU_INC ?= include/onekvm/uapi
RK := $(B)/rk
RK_CXXFLAGS = $(CXXFLAGS) -I$(RKNPU_INC) -Ibackends/rknpu -Itools/rknpu-compile -fPIC
RK_HDRS := $(wildcard backends/rknpu/*.h tools/rknpu-compile/*.h) include/onekvm/npu_backend_v1.h $(RKNPU_INC)/onekvm_rknpu.h
RK_RUNTIME := $(RK)/runtime.o $(RK)/rkpu_format.o $(RK)/reference.o $(RK)/cpu_ops.o $(RK)/cpu_ops16.o $(RK)/cpu_opsf.o
RK_TOOLS := $(RK_RUNTIME) $(RK)/compiler.o $(RK)/soc.o $(RK)/emulator.o $(RK)/spec.o $(RK)/json.o
RK_TOOLS += $(RK)/graph.o $(RK)/tflite.o $(RK)/graph_ref.o $(RK)/graph_compile.o $(RK)/graph16.o
RK_TOOLS += $(RK)/onnx_reader.o $(RK)/onnx_import.o
rknpu: $(B)/onekvm-npu-rknpu.so
rknpu-tools: $(B)/rknpu-compile $(B)/rknpu-sweep $(B)/rknpu-o1 $(B)/rknpu-regs $(B)/rknpu-graph $(B)/rknpu-run \
	$(B)/rknpu-ops16-simd $(B)/rknpu-opsf

$(RK):
	mkdir -p $@
# Float kernels give the same bits on every target only without contraction.
$(RK)/cpu_opsf.o: backends/rknpu/cpu_opsf.cpp $(RK_HDRS) | $(RK)
	$(CXX) $(RK_CXXFLAGS) -ffp-contract=off -c -o $@ $<
$(RK)/rknpu_opsf.o: tests/rknpu_opsf.cpp $(RK_HDRS) | $(RK)
	$(CXX) $(RK_CXXFLAGS) -ffp-contract=off -c -o $@ $<
$(RK)/%.o: backends/rknpu/%.cpp $(RK_HDRS) | $(RK)
	$(CXX) $(RK_CXXFLAGS) -c -o $@ $<
$(RK)/%.o: tools/rknpu-compile/%.cpp $(RK_HDRS) | $(RK)
	$(CXX) $(RK_CXXFLAGS) -c -o $@ $<
$(RK)/sweep.o: tools/rknpu-sweep/sweep.cpp $(RK_HDRS) | $(RK)
	$(CXX) $(RK_CXXFLAGS) -c -o $@ $<
$(RK)/run.o: tools/rknpu-run/run.cpp $(RK_HDRS) | $(RK)
	$(CXX) $(RK_CXXFLAGS) -c -o $@ $<
$(RK)/%.o: tests/%.cpp $(RK_HDRS) | $(RK)
	$(CXX) $(RK_CXXFLAGS) -U_FORTIFY_SOURCE -c -o $@ $<

$(B)/onekvm-npu-rknpu.so: $(RK)/rknpu_backend.o $(RK)/device_kernel.o $(RK_RUNTIME)
	$(CXX) $(RK_CXXFLAGS) -shared -o $@ $^ $(LDFLAGS)
$(B)/rknpu-compile: $(RK)/main.o $(RK_TOOLS)
	$(CXX) $(RK_CXXFLAGS) -o $@ $^ $(LDFLAGS)
$(B)/rknpu-sweep: $(RK)/sweep.o $(RK)/device_kernel.o $(RK_TOOLS)
	$(CXX) $(RK_CXXFLAGS) -o $@ $^ $(LDFLAGS)
# Runs a .rkpu model on the device or the emulator; times and tensor dumps.
$(B)/rknpu-run: $(RK)/run.o $(RK)/device_kernel.o $(RK_TOOLS)
	$(CXX) $(RK_CXXFLAGS) -o $@ $^ $(LDFLAGS)
# TFLite model info and the bit-exact CPU reference of a whole graph.
$(B)/rknpu-graph: $(RK)/graph_main.o $(RK_TOOLS)
	$(CXX) $(RK_CXXFLAGS) -o $@ $^ $(LDFLAGS)
# Driver checks for milestone O1; C, needs only the UAPI header.
$(B)/rknpu-o1: tools/rknpu-o1/rknpu-o1.c $(RKNPU_INC)/onekvm_rknpu.h | $(B)
	$(CC) $(CFLAGS) -std=gnu11 -I$(RKNPU_INC) -o $@ $< $(LDFLAGS)
# Register read, write and probe through /dev/mem; bring-up only.
$(B)/rknpu-regs: tools/rknpu-regs/rknpu-regs.c | $(B)
	$(CC) $(CFLAGS) -std=gnu11 -o $@ $< $(LDFLAGS)
$(B)/rknpu-unit: $(RK)/rknpu_unit.o $(RK_TOOLS)
	$(CXX) $(RK_CXXFLAGS) -o $@ $^ $(LDFLAGS)
$(B)/rknpu-ops16-unit: $(RK)/rknpu_ops16_unit.o $(RK_TOOLS)
	$(CXX) $(RK_CXXFLAGS) -o $@ $^ $(LDFLAGS)
# SIMD kernels against their scalar code; portable, run it on the target.
$(B)/rknpu-ops16-simd: $(RK)/rknpu_ops16_simd.o $(RK)/cpu_ops16.o
	$(CXX) $(RK_CXXFLAGS) -o $@ $^ $(LDFLAGS)
# Float kernels: accuracy and the same output bits on every target.
$(B)/rknpu-opsf: $(RK)/rknpu_opsf.o $(RK)/cpu_opsf.o $(RK)/cpu_ops16.o
	$(CXX) $(RK_CXXFLAGS) -o $@ $^ $(LDFLAGS)
$(B)/rknpu-graph-unit: $(RK)/rknpu_graph_unit.o $(RK_TOOLS)
	$(CXX) $(RK_CXXFLAGS) -o $@ $^ $(LDFLAGS)
# ONNX reader only; needs nothing else from the compiler.
$(B)/rknpu-onnx-unit: $(RK)/rknpu_onnx_unit.o $(RK)/onnx_reader.o
	$(CXX) $(RK_CXXFLAGS) -o $@ $^ $(LDFLAGS)
$(B)/rknpu_fake_device.so: $(RK)/rknpu_fake_device.o $(RK_TOOLS)
	$(CXX) $(RK_CXXFLAGS) -shared -o $@ $^ -ldl

# Regenerate the register header from Mesa's registers.xml.
rknpu-registers:
	python3 -I tools/rknpu-compile/gen_registers.py tools/rknpu-compile/registers.xml > tools/rknpu-compile/rknpu_registers.h

rknpu-test: $(B)/onekvm-npud $(B)/onekvm-npu $(B)/rknpu-unit $(B)/rknpu-ops16-unit $(B)/rknpu-graph-unit $(B)/rknpu-onnx-unit rknpu-tools $(B)/onekvm-npu-rknpu.so $(B)/rknpu_fake_device.so $(B)/conformance
	$(B)/rknpu-unit
	$(B)/rknpu-ops16-unit
	$(B)/rknpu-ops16-simd 2000
	$(B)/rknpu-opsf
	$(B)/rknpu-graph-unit
	$(B)/rknpu-onnx-unit
	$(B)/rknpu-sweep --emulate --family all --repeat 2 --quiet
	B=$(B) tests/rknpu-fake-test.sh
	B=$(B) tests/rknpu-o1-test.sh
	B=$(B) tests/rknpu-limit-test.sh

$(B)/onekvm-npu-cpu.so: backends/cpu/cpu_backend.cpp include/onekvm/npu_backend_v1.h | $(B)
	$(CXX) $(CXXFLAGS) -I$(ORT)/include -fPIC -shared -o $@ $< -L$(ORT)/lib -lonnxruntime -Wl,-rpath,$(abspath $(ORT))/lib -pthread

$(B):
	mkdir -p $@

$(B)/onekvm-npu-mock.so: backends/mock/mock_backend.cpp include/onekvm/npu_backend_v1.h | $(B)
	$(CXX) $(CXXFLAGS) -fPIC -shared -o $@ $< $(LDFLAGS)

$(B)/onekvm-npud: src/npud.cpp include/onekvm/npu_backend_v1.h include/onekvm/npu_protocol_v1.h | $(B)
	$(CXX) $(CXXFLAGS) -o $@ $< -ldl -pthread $(LDFLAGS)

$(B)/onekvm-npu: src/npu_cli.cpp include/onekvm/npu_protocol_v1.h | $(B)
	$(CXX) $(CXXFLAGS) -o $@ $< $(LDFLAGS)

$(B)/conformance: tests/conformance.cpp include/onekvm/npu_backend_v1.h | $(B)
	$(CXX) $(CXXFLAGS) -o $@ $< -ldl -pthread $(LDFLAGS)

test: all
	printf 'ONEKVM-MOCK 4 2.5 20' > $(B)/mock.model
	printf '\000\000\200\077\000\000\000\100\000\000\100\100\000\000\200\100' > $(B)/mock-in.bin
	printf '\000\000\040\100\000\000\240\100\000\000\360\100\000\000\040\101' > $(B)/mock-out.bin
	$(B)/conformance $(B)/onekvm-npu-mock.so $(B)/mock.model $(B)/mock-in.bin -- $(B)/mock-out.bin
	tests/cancel-test.sh
	tests/user-models-test.sh
	tests/load-file-test.sh
	tests/concurrent-test.sh
	tests/evict-test.sh
	$(MAKE) rknpu-test

PREFIX ?= /usr
DESTDIR ?=
# Daemon, client and units; backends are installed by their own packages.
install: $(B)/onekvm-npud $(B)/onekvm-npu
	install -Dm0755 $(B)/onekvm-npud $(DESTDIR)$(PREFIX)/bin/onekvm-npud
	install -Dm0755 $(B)/onekvm-npu $(DESTDIR)$(PREFIX)/bin/onekvm-npu
	install -Dm0644 systemd/onekvm-npu.socket $(DESTDIR)$(PREFIX)/lib/systemd/system/onekvm-npu.socket
	install -Dm0644 systemd/onekvm-npu.service $(DESTDIR)$(PREFIX)/lib/systemd/system/onekvm-npu.service
	install -Dm0644 systemd/onekvm-npu.tmpfiles $(DESTDIR)$(PREFIX)/lib/tmpfiles.d/onekvm-npu.conf
	install -Dm0644 include/onekvm/npu_backend_v1.h $(DESTDIR)$(PREFIX)/include/onekvm/npu_backend_v1.h
	install -Dm0644 include/onekvm/npu_protocol_v1.h $(DESTDIR)$(PREFIX)/include/onekvm/npu_protocol_v1.h
	install -Dm0644 include/onekvm/npu_client.hpp $(DESTDIR)$(PREFIX)/include/onekvm/npu_client.hpp

# Plugin Marketplace package (npu-runtime): manifest and health check only;
# its recipe depends on the runtime packages.
EXT_PREFIX ?= /data/onekvm/apps/npu-runtime/0.1.0
VERSION ?= 0.1.0
ARCH ?= unknown
install-extension:
	install -Dm0755 extension/onekvm-npu-runtime $(DESTDIR)$(EXT_PREFIX)/bin/onekvm-npu-runtime
	install -d $(DESTDIR)$(EXT_PREFIX)
	sed -e 's/@VERSION@/$(VERSION)/g' -e 's/@ARCH@/$(ARCH)/g' extension/manifest.json.in > $(DESTDIR)$(EXT_PREFIX)/manifest.json
	chmod 0644 $(DESTDIR)$(EXT_PREFIX)/manifest.json

# rknpu device test tools (separate debug package).
install-rknpu-tools: rknpu-tools
	install -Dm0755 $(B)/rknpu-o1 $(DESTDIR)$(PREFIX)/bin/rknpu-o1
	install -Dm0755 $(B)/rknpu-regs $(DESTDIR)$(PREFIX)/bin/rknpu-regs
	install -Dm0755 $(B)/rknpu-sweep $(DESTDIR)$(PREFIX)/bin/rknpu-sweep
	install -Dm0755 $(B)/rknpu-compile $(DESTDIR)$(PREFIX)/bin/rknpu-compile
	install -Dm0755 $(B)/rknpu-graph $(DESTDIR)$(PREFIX)/bin/rknpu-graph
	install -Dm0755 $(B)/rknpu-run $(DESTDIR)$(PREFIX)/bin/rknpu-run
	install -Dm0755 $(B)/rknpu-ops16-simd $(DESTDIR)$(PREFIX)/bin/rknpu-ops16-simd
	install -Dm0755 $(B)/rknpu-opsf $(DESTDIR)$(PREFIX)/bin/rknpu-opsf

install-backend-%: $(B)/onekvm-npu-%.so
	install -Dm0755 $< $(DESTDIR)$(PREFIX)/lib/onekvm-npu/backends/$(notdir $<)

clean:
	rm -rf $(B)
.PHONY: all ax cpu cvi rknpu rknpu-tools rknpu-registers rknpu-test install install-extension install-rknpu-tools test clean
