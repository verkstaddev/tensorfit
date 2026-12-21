package tensorfit

import (
	"strings"
	"testing"
)

func TestPlanCheapestCandidatesAndMaxGPUs(t *testing.T) {
	t.Parallel()
	cat := syntheticCatalogForTest(t)
	base := PlanInput{
		ModelID: "test-8b", GPUs: []GPUAllocation{{ID: "small", Count: 2}},
		Context: 32, Batch: 1, Quant: "fp16", MaxGPUs: 4, Options: syntheticOptions(),
	}

	// One mid GPU does not fit 16 GB of weights; two cost $400. One big $500 card also fits.
	base.Candidates = []string{"mid", "big"}
	res, err := Plan(cat, base)
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	c := res.Results[0].Cheapest
	if c == nil || c.GPU != "mid" || c.Count != 2 || c.TotalPriceUSD != 400 || c.CapacityBytes != 21_474_836_480 {
		t.Fatalf("cheapest = %+v, want 2x mid for $400", c)
	}
	// Two mid cards: per rank 8,000,000,000 + 2,097,152 bytes at 600 GB/s * 0.9.
	if !closeEnough(c.TokensPerSec, 67.48230991734903) {
		t.Errorf("mid x2 tokens/s = %.12f, want 67.48230991734903", c.TokensPerSec)
	}
	if res.CheapestFit == nil || res.CheapestFit.Quant != "fp16" || res.CheapestFit.GPU != "mid" {
		t.Errorf("overall cheapest = %+v", res.CheapestFit)
	}
	if got := strings.Join(res.Request.CandidateGPUs, ","); got != "mid,big" {
		t.Errorf("candidate summary = %q", got)
	}

	// Candidate order does not change the answer, and duplicates resolve once.
	base.Candidates = []string{"big", "mid", "mid"}
	res, err = Plan(cat, base)
	if err != nil {
		t.Fatalf("Plan duplicate candidates: %v", err)
	}
	if got := strings.Join(res.Request.CandidateGPUs, ","); got != "big,mid" {
		t.Errorf("deduplicated candidates = %q, want big,mid", got)
	}
	if c := res.Results[0].Cheapest; c == nil || c.GPU != "mid" || c.Count != 2 {
		t.Errorf("cheapest with reordered candidates = %+v", c)
	}

	// With one GPU allowed and only mid candidates, nothing fits.
	base.Candidates = []string{"mid"}
	base.MaxGPUs = 1
	res, err = Plan(cat, base)
	if err != nil {
		t.Fatalf("Plan max_gpus 1: %v", err)
	}
	if res.Results[0].Cheapest != nil || res.CheapestFit != nil {
		t.Errorf("expected no cheapest fit: %+v / %+v", res.Results[0].Cheapest, res.CheapestFit)
	}
	// The requested setup still fits on its own, and its speed is unaffected by the search.
	if !res.Results[0].Fits || res.Results[0].TokensPerSec <= 0 {
		t.Errorf("setup result should still fit: %+v", res.Results[0])
	}
}

func TestCheapestTieBreaking(t *testing.T) {
	t.Parallel()
	set := func(price, tps float64, count int, gpu string) CheapestFit {
		return CheapestFit{TotalPriceUSD: price, TokensPerSec: tps, Count: count, GPU: gpu}
	}
	cases := []struct {
		name string
		a, b CheapestFit
		want bool
	}{
		{"lower price wins", set(100, 10, 2, "z"), set(200, 100, 1, "a"), true},
		{"higher price loses", set(200, 100, 1, "a"), set(100, 10, 2, "z"), false},
		{"equal price faster wins", set(100, 50, 4, "z"), set(100, 40, 1, "a"), true},
		{"equal price slower loses", set(100, 40, 1, "a"), set(100, 50, 4, "z"), false},
		{"equal price and speed fewer GPUs wins", set(100, 50, 1, "z"), set(100, 50, 2, "a"), true},
		{"equal price and speed more GPUs loses", set(100, 50, 2, "a"), set(100, 50, 1, "z"), false},
		{"equal price speed and count lower GPU id wins", set(100, 50, 1, "a"), set(100, 50, 1, "b"), true},
		{"identical is not cheaper", set(100, 50, 1, "a"), set(100, 50, 1, "a"), false},
	}
	for _, tc := range cases {
		if got := cheaperSet(tc.a, tc.b); got != tc.want {
			t.Errorf("%s: cheaperSet = %v, want %v", tc.name, got, tc.want)
		}
	}

	mk := func(id string, c CheapestFit) QuantResult {
		c.Quant = ""
		return QuantResult{Quant: QuantInfo{ID: id}, Cheapest: &c}
	}
	// Equal price, speed and count: catalog order wins, not GPU id.
	got := pickOverallCheapest([]QuantResult{
		mk("q4", set(100, 50, 1, "z")),
		mk("q5", set(100, 50, 1, "a")),
	})
	if got == nil || got.Quant != "q4" {
		t.Errorf("catalog-order tie = %+v, want q4", got)
	}
	// Equal price and count, faster format wins even when it comes later.
	got = pickOverallCheapest([]QuantResult{
		mk("q4", set(100, 40, 1, "a")),
		mk("q5", set(100, 50, 1, "z")),
	})
	if got == nil || got.Quant != "q5" {
		t.Errorf("speed tie = %+v, want q5", got)
	}
	// Equal price and speed, fewer GPUs wins.
	got = pickOverallCheapest([]QuantResult{
		mk("q4", set(100, 50, 2, "a")),
		mk("q5", set(100, 50, 1, "z")),
	})
	if got == nil || got.Quant != "q5" {
		t.Errorf("count tie = %+v, want q5", got)
	}
	if got := pickOverallCheapest([]QuantResult{{Quant: QuantInfo{ID: "q4"}}}); got != nil {
		t.Errorf("no cheapest results should return nil, got %+v", got)
	}
	// The returned pointer must be a copy, not an alias into the results slice.
	results := []QuantResult{mk("q4", set(100, 50, 1, "a"))}
	got = pickOverallCheapest(results)
	got.Count = 9
	if results[0].Cheapest.Count != 1 {
		t.Error("pickOverallCheapest aliased the input result")
	}
}
