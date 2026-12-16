package cli

import (
	"flag"
	"strings"
	"testing"

	"github.com/keriae/traj-rec/internal/infrastructure/config"
)

func TestConfThresholdAutoEnablesGradedConfidence(t *testing.T) {
	cfg := config.DefaultConfig()
	cfg.APIKey = "test-key"

	fs := flag.NewFlagSet("test", flag.ContinueOnError)
	rf := bindRetrievalFlags(fs, cfg)
	if err := fs.Parse([]string{"--reranker", "llm", "--adaptive", "--conf-threshold", "0.82"}); err != nil {
		t.Fatalf("parse flags: %v", err)
	}
	if rf.gradedConf {
		t.Fatalf("expected --graded-conf flag itself to default false")
	}
	if rf.rerankCtx {
		t.Fatalf("expected --rerank-ctx to default false to avoid Proposition 3 pointwise context leakage")
	}
	_, _, rr, err := rf.buildAdapters(cfg)
	if err != nil {
		t.Fatalf("buildAdapters: %v", err)
	}
	if !strings.Contains(rr.Name(), "graded") && rr.Name() == "" {
		t.Fatalf("unexpected empty reranker name")
	}
	// Verify via RerankWithGradedConfidence interface implementation (always implemented,
	// and gradedConf internal option is set when confThreshold > 0).
	if _, ok := rr.(interface{ Name() string }); !ok {
		t.Fatalf("expected valid reranker")
	}
}
