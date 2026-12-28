# ffp-contract=off keeps the arithmetic identical in both languages.
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic -ffp-contract=off

all: regime_detector_cpp regime_detector_rs
regime_detector_cpp: $(wildcard cpp/*)
	$(CXX) $(CXXFLAGS) cpp/main.cpp -o $@
regime_detector_rs: $(wildcard rust/src/*)
	cd rust && cargo build --release -q && cp target/release/regime-detector ../regime_detector_rs
results: regime_detector_cpp
	./regime_detector_cpp run results
	python3 scripts/plot.py
# Unit tests in each language, then both programs must print exactly the same numbers.
test: all
	./regime_detector_cpp test
	cd rust && cargo test --release -q
	./regime_detector_cpp check > /tmp/regime_detector_cpp.txt
	./regime_detector_rs check > /tmp/regime_detector_rs.txt
	diff /tmp/regime_detector_cpp.txt /tmp/regime_detector_rs.txt && echo "C++ and Rust agree"
clean:
	rm -rf regime_detector_cpp regime_detector_rs rust/target
.PHONY: all results test clean
