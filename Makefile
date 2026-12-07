# abla-grad. COMPILER defaults to the installed ablac; the CUDA tests need a GPU and the shell (nix-shell shell.nix).
COMPILER ?= ablac
BUILD := build

.PHONY: test test-host
test: test-host

# Tests that need no device.
test-host:
	mkdir -p $(BUILD)
	$(COMPILER) build tests/backend_interface_test.ab -o $(BUILD)/backend_interface_test --fast --no-cache && $(BUILD)/backend_interface_test
	$(COMPILER) build tests/platform_test.ab -o $(BUILD)/platform_test --fast --no-cache && $(BUILD)/platform_test $(BUILD)/platform-fixture.gguf
	tests/entry_imports_test.sh
	$(COMPILER) build tests/kernel_set_test.ab -o $(BUILD)/kernel_set_test --fast --no-cache && $(BUILD)/kernel_set_test
	$(COMPILER) build tests/metal_backend_test.ab -o $(BUILD)/metal_backend_test --fast --no-cache && $(BUILD)/metal_backend_test
	$(COMPILER) build tests/metal_recording_test.ab -o $(BUILD)/metal_recording_test --fast --no-cache && $(BUILD)/metal_recording_test
	$(COMPILER) build tests/metal_probe_test.ab -o $(BUILD)/metal_probe_test --fast --no-cache && $(BUILD)/metal_probe_test
	$(COMPILER) build tests/weights_test.ab -o $(BUILD)/weights_test --fast --no-cache && $(BUILD)/weights_test $(BUILD)/weights-fixture.gguf
	$(COMPILER) build tests/ops_test.ab -o $(BUILD)/ops_test --fast --no-cache && $(BUILD)/ops_test
	$(COMPILER) build tests/compare_test.ab -o $(BUILD)/compare_test --fast --no-cache && $(BUILD)/compare_test
	tests/compare_cli_test.sh $(COMPILER)
	$(COMPILER) build tests/gguf_reader_test.ab -o $(BUILD)/gguf_reader_test --fast --no-cache && $(BUILD)/gguf_reader_test $(BUILD)/gguf-fixture.gguf
	$(COMPILER) build tools/pack-inkling.ab -o $(BUILD)/pack-inkling --fast --no-cache
	$(COMPILER) build tests/pack_inkling_test.ab -o $(BUILD)/pack_inkling_test --fast --no-cache
	@dir=$$(mktemp -d) && trap 'rm -f -- "$$dir/input.gguf" "$$dir/output.gguf"; rmdir -- "$$dir"' EXIT && $(BUILD)/pack_inkling_test $(BUILD)/pack-inkling "$$dir"
	$(COMPILER) build tests/generate_host_test.ab -o $(BUILD)/generate_host_test --fast --no-cache && $(BUILD)/generate_host_test
	$(COMPILER) build tests/serve_tool_schema_test.ab -o $(BUILD)/serve_tool_schema_test --fast --no-cache && $(BUILD)/serve_tool_schema_test
	$(COMPILER) build tests/serve_request_test.ab -o $(BUILD)/serve_request_test --fast --no-cache && $(BUILD)/serve_request_test
	$(COMPILER) build tests/serve_arguments_test.ab -o $(BUILD)/serve_arguments_test --fast --no-cache && $(BUILD)/serve_arguments_test
	$(COMPILER) build tests/serve_queue_test.ab -o $(BUILD)/serve_queue_test --fast --no-cache && $(BUILD)/serve_queue_test
	$(COMPILER) build tests/qwen4_host_test.ab -o $(BUILD)/qwen4_host_test --fast --no-cache && $(BUILD)/qwen4_host_test
	$(COMPILER) build tests/qwen4_serve_test.ab -o $(BUILD)/qwen4_serve_test --fast --no-cache && $(BUILD)/qwen4_serve_test
	tools/test-fuse.sh $(COMPILER)

# Tests that need the GPU (the CUDA backend and its kernels). Run in `nix-shell shell.nix`.
.PHONY: test-gpu
test-gpu:
	mkdir -p $(BUILD)
	for test in tests/kernels/*_test.ab; do \
		name=$$(basename $$test .ab); \
		$(COMPILER) build $$test -o $(BUILD)/$$name --fast --no-cache && $(BUILD)/$$name || exit 1; \
	done

# The kernel tests that cover the metal kernel set (tests/kernels/metal-tests.txt), with ABLA_GRAD_KERNELS=metal: the
# Metal kernels compiled to PTX on the CUDA device. Run in `nix-shell shell.nix`.
.PHONY: test-gpu-metal
test-gpu-metal:
	mkdir -p $(BUILD)
	count=0; for name in $$(sed 's/#.*//' tests/kernels/metal-tests.txt); do \
		out=$(BUILD)/$$(basename $$name); \
		$(COMPILER) build tests/kernels/$$name.ab -o $$out --fast --no-cache && ABLA_GRAD_KERNELS=metal $$out || exit 1; \
		count=$$((count + 1)); \
	done; echo "metal kernel set: $$count kernel tests passed"
