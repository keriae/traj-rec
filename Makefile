.PHONY: build test test-race vet lint fmt figures clean

BIN := bin/traj-rec

build:
	@mkdir -p bin
	go build -trimpath -o $(BIN) ./cmd/traj-rec

test:
	go test -count=1 ./...

test-race:
	go test -race -cover -count=1 ./...

vet:
	go vet ./...

fmt:
	gofmt -s -w cmd internal

lint: vet
	@if command -v golangci-lint >/dev/null 2>&1; then \
		golangci-lint run ./...; \
	else \
		echo "golangci-lint not installed; ran go vet instead"; \
	fi

figures:
	python3 figures/generate_figures.py

clean:
	rm -rf bin
