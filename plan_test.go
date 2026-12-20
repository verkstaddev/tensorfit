package tensorfit

import (
	"encoding/json"
	"math"
	"reflect"
	"strings"
	"testing"
)

func syntheticCatalogForTest(t *testing.T) *Catalog {
	t.Helper()
	m := Model{
		ID: "test-8b", Name: "Test 8B", Parameters: 8_000_000_000,
		Layers: 32, HiddenSize: 4096, AttentionHeads: 32, KVHeads: 8, HeadDim: 128,
		VocabSize: 128000, MaxContext: 32768,
	}
	gpus := []GPU{
		{ID: "small", Name: "Small GPU", VRAMMiB: 8192, MemoryBandwidthGBs: 400, ComputeClass: "consumer", PriceUSD: 100},
		{ID: "mid", Name: "Mid GPU", VRAMMiB: 10240, MemoryBandwidthGBs: 600, ComputeClass: "consumer", PriceUSD: 200},
		{ID: "value", Name: "Value GPU", VRAMMiB: 15360, MemoryBandwidthGBs: 800, ComputeClass: "datacenter", PriceUSD: 250},
		{ID: "big", Name: "Big GPU", VRAMMiB: 20480, MemoryBandwidthGBs: 1000, ComputeClass: "datacenter", PriceUSD: 500},
	}
	quants := []Quant{
		{ID: "fp16", Name: "FP16", Bits: 16},
		{ID: "int8", Name: "INT8 g128", Bits: 8, GroupSize: 128, ScaleBytes: 2},
		{ID: "q4", Name: "4-bit g128", Bits: 4, GroupSize: 128, ScaleBytes: 2, ZeroBytes: 2},
		{ID: "q5", Name: "5-bit g128", Bits: 5, GroupSize: 128, ScaleBytes: 2, ZeroBytes: 2},
	}
	cat, err := NewCatalog([]Model{m}, gpus, quants)
	if err != nil {
		t.Fatalf("synthetic catalog: %v", err)
	}
	return cat
}

// syntheticOptions removes reserve and framework overhead so every expected
// byte can be checked by hand. The 16-token prefill chunk keeps activations
// at 16*4096*12*2 = 1,572,864 bytes per rank for any context of 16 or more.
func syntheticOptions() Options {
	return Options{
		ReservePercent:              0,
		FrameworkOverheadMiB:        0,
		PrefillChunk:                16,
		ActivationElementsPerHidden: 12,
		TPEfficiency:                0.9,
	}
}

func closeEnough(got, want float64) bool {
	diff := math.Abs(got - want)
	return diff <= 1e-9 || diff <= 1e-9*math.Abs(want)
}

func TestPlanSyntheticHandChecked(t *testing.T) {
	t.Parallel()
	cat := syntheticCatalogForTest(t)
	res, err := Plan(cat, PlanInput{
		ModelID: "test-8b",
		GPUs:    []GPUAllocation{{ID: "small", Count: 2}},
		Context: 32,
		Batch:   1,
		Quant:   "all",
		MaxGPUs: 4,
		Options: syntheticOptions(),
	})
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if res.SchemaVersion != SchemaVersion || res.Model.ID != "test-8b" {
		t.Fatalf("header = schema %d, model %q", res.SchemaVersion, res.Model.ID)
	}
	if res.Setup.Ranks != 2 || res.Setup.CapacityBytes != 17_179_869_184 || res.Setup.TotalPriceUSD != 200 {
		t.Fatalf("setup = %+v", res.Setup)
	}
	if len(res.Setup.GPUs) != 2 || res.Setup.GPUs[0].VRAMBytes != 8_589_934_592 {
		t.Fatalf("setup GPUs = %+v", res.Setup.GPUs)
	}
	wantCandidates := "small,mid,value,big"
	if got := strings.Join(res.Request.CandidateGPUs, ","); got != wantCandidates {
		t.Fatalf("candidate GPUs = %q, want %q", got, wantCandidates)
	}
	if res.Request.Context != 32 || res.Request.Batch != 1 || res.Request.Quant != "all" || res.Request.MaxGPUs != 4 {
		t.Fatalf("request summary = %+v", res.Request)
	}
	if res.Request.Options != syntheticOptions() {
		t.Fatalf("request options = %+v", res.Request.Options)
	}

	// Common values for a 1-sequence, 32-token plan:
	// KV = 2 (K,V) * 2 bytes * 32 layers * 8 heads * 128 dim * 32 tokens = 4,194,304.
	// Activations = 16 tokens * 4096 hidden * 12 elements * 2 bytes = 1,572,864 per rank.
	type row struct {
		quant, cheapGPU                     string
		fits                                bool
		maxCtx                              int
		tps                                 float64
		weights, payload, overhead, kv      int64
		activations, overheadTotal, reserve int64
		used, total, headroom               int64
		cheapCount                          int
		cheapPrice                          float64
		cheapCap                            int64
		cheapTPS                            float64
	}
	const (
		kv      = int64(4_194_304)
		actEach = int64(1_572_864)
		actAll  = int64(3_145_728)
		capAll  = int64(17_179_869_184)
		capOne  = int64(8_589_934_592)
	)
	rows := []row{
		// 8e9 params * 2 B = 16e9. Two 8 GiB ranks hold 8e9 + 2,097,152 KV + 1,572,864 act each.
		{"fp16", "small", true, 8977, 44.98820661156602, 16_000_000_000, 16_000_000_000, 0, kv, actAll, 0, 0, 16_007_340_032, 16_007_340_032, 1_172_529_152, 2, 200, capAll, 44.98820661156602},
		// 8e9 payload + 125e6 metadata = 8,125,000,000. One 8 GiB rank fits at 32 tokens.
		{"int8", "small", true, 32768, 88.569663004084, 8_125_000_000, 8_000_000_000, 125_000_000, kv, actAll, 0, 0, 8_132_340_032, 8_132_340_032, 9_047_529_152, 1, 100, capOne, 49.20536833560228},
		// 4e9 payload + 250e6 metadata = 4,250,000,000.
		{"q4", "small", true, 32768, 169.244737910307, 4_250_000_000, 4_000_000_000, 250_000_000, kv, actAll, 0, 0, 4_257_340_032, 4_257_340_032, 12_922_529_152, 1, 100, capOne, 94.02485439461488},
		// 5e9 payload + 250e6 metadata = 5,250,000,000.
		{"q5", "small", true, 32768, 137.033379114257, 5_250_000_000, 5_000_000_000, 250_000_000, kv, actAll, 0, 0, 5_257_340_032, 5_257_340_032, 11_922_529_152, 1, 100, capOne, 76.12965506347594},
	}
	if len(res.Results) != len(rows) {
		t.Fatalf("results = %d, want %d", len(res.Results), len(rows))
	}
	for i, want := range rows {
		got := res.Results[i]
		if got.Quant.ID != want.quant || got.Fits != want.fits || got.MaxContext != want.maxCtx {
			t.Errorf("%s: id/fits/max = %s/%v/%d, want %s/%v/%d", want.quant, got.Quant.ID, got.Fits, got.MaxContext, want.quant, want.fits, want.maxCtx)
		}
		if !closeEnough(got.TokensPerSec, want.tps) {
			t.Errorf("%s: tokens/s = %.12f, want %.12f", want.quant, got.TokensPerSec, want.tps)
		}
		m := got.Memory
		if m.WeightsBytes != want.weights || m.WeightsPayloadBytes != want.payload || m.WeightsOverheadBytes != want.overhead ||
			m.KVCacheBytes != want.kv || m.ActivationsBytes != want.activations || m.FrameworkOverheadBytes != want.overheadTotal ||
			m.ReserveBytes != want.reserve || m.UsedBytes != want.used || m.TotalBytes != want.total ||
			m.CapacityBytes != capAll || m.HeadroomBytes != want.headroom {
			t.Errorf("%s: memory = %+v, want row %+v", want.quant, m, want)
		}
		if m.UsedBytes != m.WeightsBytes+m.KVCacheBytes+m.ActivationsBytes+m.FrameworkOverheadBytes {
			t.Errorf("%s: used %d does not equal the sum of its lines", want.quant, m.UsedBytes)
		}
		if m.TotalBytes != m.UsedBytes+m.ReserveBytes || m.HeadroomBytes != m.CapacityBytes-m.TotalBytes {
			t.Errorf("%s: total/headroom do not add up: %+v", want.quant, m)
		}
		if len(got.Split) != 2 {
			t.Fatalf("%s: split has %d ranks, want 2", want.quant, len(got.Split))
		}
		for rank, s := range got.Split {
			if s.Rank != rank || s.GPU != "small" || !s.Fits {
				t.Errorf("%s rank %d: identity/fits = %+v", want.quant, rank, s)
			}
			if s.WeightsBytes+s.KVCacheBytes+s.ActivationsBytes+s.FrameworkOverheadBytes != s.UsedBytes {
				t.Errorf("%s rank %d: used does not equal the sum of its lines", want.quant, rank)
			}
			if s.TotalBytes != s.UsedBytes+s.ReserveBytes || s.HeadroomBytes != s.CapacityBytes-s.TotalBytes {
				t.Errorf("%s rank %d: total/headroom do not add up", want.quant, rank)
			}
		}
		if got.Cheapest == nil {
			t.Fatalf("%s: cheapest is nil", want.quant)
		}
		c := got.Cheapest
		if c.Quant != "" || c.GPU != want.cheapGPU || c.Count != want.cheapCount || c.TotalPriceUSD != want.cheapPrice ||
			c.CapacityBytes != want.cheapCap || !closeEnough(c.TokensPerSec, want.cheapTPS) {
			t.Errorf("%s: cheapest = %+v, want GPU %s count %d price %v cap %d tps %v", want.quant, c, want.cheapGPU, want.cheapCount, want.cheapPrice, want.cheapCap, want.cheapTPS)
		}
	}

	// Spot-check the complete fp16 shard by hand.
	wantShard := RankUsage{
		Rank: 0, GPU: "small", WeightsBytes: 8_000_000_000, KVCacheBytes: 2_097_152,
		ActivationsBytes: 1_572_864, FrameworkOverheadBytes: 0, ReserveBytes: 0,
		UsedBytes: 8_003_670_016, TotalBytes: 8_003_670_016, CapacityBytes: 8_589_934_592,
		HeadroomBytes: 586_264_576, Fits: true,
	}
	if res.Results[0].Split[0] != wantShard {
		t.Errorf("fp16 rank 0 = %+v, want %+v", res.Results[0].Split[0], wantShard)
	}
	wantShard.Rank = 1
	if res.Results[0].Split[1] != wantShard {
		t.Errorf("fp16 rank 1 = %+v, want %+v", res.Results[0].Split[1], wantShard)
	}

	// All four formats cost $100 for one small GPU, so the fastest one wins:
	// q4 at 400 GB/s / (4,250,000,000 + 4,194,304) bytes = 94.02485 tokens/s.
	overall := res.CheapestFit
	if overall == nil {
		t.Fatal("overall cheapest is nil")
	}
	if overall.Quant != "q4" || overall.GPU != "small" || overall.Count != 1 || overall.PricePerGPUUSD != 100 ||
		overall.TotalPriceUSD != 100 || overall.CapacityBytes != capOne || !closeEnough(overall.TokensPerSec, 94.02485439461488) {
		t.Errorf("overall cheapest = %+v", overall)
	}
}

func TestPlanQuantFilterAndMaxContextBoundary(t *testing.T) {
	t.Parallel()
	cat := syntheticCatalogForTest(t)
	base := PlanInput{
		ModelID: "test-8b", GPUs: []GPUAllocation{{ID: "small", Count: 2}},
		Context: 8978, Batch: 1, Quant: "fp16", MaxGPUs: 4, Options: syntheticOptions(),
	}

	// 8,978 tokens is one token past the fp16 limit of 8,977 on two 8 GiB ranks.
	res, err := Plan(cat, base)
	if err != nil {
		t.Fatalf("Plan at 8978: %v", err)
	}
	if len(res.Results) != 1 || res.Request.Quant != "fp16" {
		t.Fatalf("quant filter failed: %d results, summary %q", len(res.Results), res.Request.Quant)
	}
	r := res.Results[0]
	if r.Fits || r.MaxContext != 8977 || r.TokensPerSec != 0 || r.TokensPerSecPerSequence != 0 {
		t.Fatalf("at 8978: fits=%v max=%d tps=%v/%v, want false/8977/0/0", r.Fits, r.MaxContext, r.TokensPerSec, r.TokensPerSecPerSequence)
	}
	// KV = 131072 * 8978 = 1,176,764,416. Total = 16e9 + KV + 2*1,572,864 = 17,179,910,144,
	// which is 40,960 bytes over the 17,179,869,184-byte setup. Each rank is 20,480 over.
	m := r.Memory
	if m.KVCacheBytes != 1_176_764_416 || m.TotalBytes != 17_179_910_144 || m.HeadroomBytes != -40_960 || r.Split[0].HeadroomBytes != -20_480 {
		t.Errorf("at 8978 memory = %+v, split[0] = %+v", m, r.Split[0])
	}
	if r.Cheapest == nil || r.Cheapest.GPU != "small" || r.Cheapest.Count != 3 || r.Cheapest.TotalPriceUSD != 300 {
		t.Errorf("at 8978 cheapest = %+v, want 3x small for $300", r.Cheapest)
	}
	if res.CheapestFit == nil || res.CheapestFit.Quant != "fp16" || res.CheapestFit.Count != 3 {
		t.Errorf("at 8978 overall cheapest = %+v", res.CheapestFit)
	}

	// At 8,977 tokens each rank has 45,056 bytes left.
	base.Context = 8977
	res, err = Plan(cat, base)
	if err != nil {
		t.Fatalf("Plan at 8977: %v", err)
	}
	r = res.Results[0]
	if !r.Fits || r.MaxContext != 8977 || r.TokensPerSec <= 0 {
		t.Fatalf("at 8977: fits=%v max=%d tps=%v, want true/8977/>0", r.Fits, r.MaxContext, r.TokensPerSec)
	}
	if r.Split[0].HeadroomBytes != 45_056 || r.Split[1].HeadroomBytes != 45_056 {
		t.Errorf("at 8977 split headroom = %d/%d, want 45056", r.Split[0].HeadroomBytes, r.Split[1].HeadroomBytes)
	}
	if r.Cheapest == nil || r.Cheapest.GPU != "small" || r.Cheapest.Count != 2 || r.Cheapest.TotalPriceUSD != 200 {
		t.Errorf("at 8977 cheapest = %+v, want 2x small for $200", r.Cheapest)
	}

	// Direct boundary check: 8,977 fits on the same ranks, 8,978 does not.
	model := cat.Models[0]
	q, _ := cat.Quant("fp16")
	ranks := []GPU{cat.GPUs[0], cat.GPUs[0]}
	if !productFitsAtContext(model, q, ranks, 8977, 1, syntheticOptions()) {
		t.Error("productFitsAtContext(8977) = false, want true")
	}
	if productFitsAtContext(model, q, ranks, 8978, 1, syntheticOptions()) {
		t.Error("productFitsAtContext(8978) = true, want false")
	}

	// The same setup and context fit q4, which is filtered on its own.
	base.Context = 8978
	base.Quant = "q4"
	res, err = Plan(cat, base)
	if err != nil {
		t.Fatalf("Plan q4: %v", err)
	}
	r = res.Results[0]
	if r.Quant.ID != "q4" || !r.Fits || r.MaxContext != 32768 || r.TokensPerSec <= 0 {
		t.Errorf("q4 at 8978 = id %s fits %v max %d tps %v", r.Quant.ID, r.Fits, r.MaxContext, r.TokensPerSec)
	}
	if r.Cheapest == nil || r.Cheapest.GPU != "small" || r.Cheapest.Count != 1 || r.Cheapest.TotalPriceUSD != 100 {
		t.Errorf("q4 cheapest = %+v, want 1x small for $100", r.Cheapest)
	}
}

func TestPlanBatchTwo(t *testing.T) {
	t.Parallel()
	cat := syntheticCatalogForTest(t)
	res, err := Plan(cat, PlanInput{
		ModelID: "test-8b", GPUs: []GPUAllocation{{ID: "small", Count: 2}},
		Context: 32, Batch: 2, Quant: "fp16", MaxGPUs: 4, Options: syntheticOptions(),
	})
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	r := res.Results[0]
	// KV = 4,194,304 * 2 = 8,388,608. Activations = 1,572,864 * 2 per rank = 3,145,728.
	// Per rank: 8e9 weights + 4,194,304 KV + 3,145,728 act = 8,007,340,032.
	if !r.Fits || r.MaxContext != 4476 {
		t.Fatalf("fits/max = %v/%d, want true/4476", r.Fits, r.MaxContext)
	}
	m := r.Memory
	if m.KVCacheBytes != 8_388_608 || m.ActivationsBytes != 6_291_456 || m.UsedBytes != 16_014_680_064 ||
		m.TotalBytes != 16_014_680_064 || m.HeadroomBytes != 1_165_189_120 {
		t.Errorf("memory = %+v", m)
	}
	s := r.Split[0]
	if s.WeightsBytes != 8_000_000_000 || s.KVCacheBytes != 4_194_304 || s.ActivationsBytes != 3_145_728 ||
		s.UsedBytes != 8_007_340_032 || s.HeadroomBytes != 582_594_560 || !s.Fits {
		t.Errorf("split[0] = %+v", s)
	}
	// One decode step per rank reads 8e9 + 4,194,304 = 8,004,194,304 bytes.
	// 400 GB/s * 0.9 / 8,004,194,304 = 44.9764194 steps/s; two sequences give 89.9528388 tokens/s.
	if !closeEnough(r.TokensPerSecPerSequence, 44.976419403024025) || !closeEnough(r.TokensPerSec, 89.95283880604805) {
		t.Errorf("tokens/s = %.12f total, %.12f per sequence", r.TokensPerSec, r.TokensPerSecPerSequence)
	}
	if r.Cheapest == nil || r.Cheapest.GPU != "small" || r.Cheapest.Count != 2 || r.Cheapest.TotalPriceUSD != 200 || !closeEnough(r.Cheapest.TokensPerSec, 89.95283880604805) {
		t.Errorf("cheapest = %+v", r.Cheapest)
	}

	// Budget per rank = 8,589,934,592 - 8e9 - 3,145,728 = 586,788,864 bytes.
	// With batch 2, each rank holds half of the KV for each context token: 131,072 bytes.
	// 586,788,864 / 131,072 = 4476.8, so context 4476 fits and 4477 does not.
	model := cat.Models[0]
	q, _ := cat.Quant("fp16")
	ranks := []GPU{cat.GPUs[0], cat.GPUs[0]}
	if !productFitsAtContext(model, q, ranks, 4476, 2, syntheticOptions()) {
		t.Error("context 4476 with batch 2 should fit")
	}
	if productFitsAtContext(model, q, ranks, 4477, 2, syntheticOptions()) {
		t.Error("context 4477 with batch 2 should not fit")
	}
}

func TestPlanHeterogeneousSetupChecksEachRank(t *testing.T) {
	t.Parallel()
	cat := syntheticCatalogForTest(t)
	res, err := Plan(cat, PlanInput{
		ModelID: "test-8b", GPUs: []GPUAllocation{{ID: "small", Count: 1}, {ID: "value", Count: 1}},
		Context: 9000, Batch: 1, Quant: "fp16", MaxGPUs: 4, Options: syntheticOptions(),
	})
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if res.Setup.Ranks != 2 || res.Setup.CapacityBytes != 24_696_061_952 || res.Setup.TotalPriceUSD != 350 {
		t.Fatalf("setup = %+v", res.Setup)
	}
	r := res.Results[0]
	// KV = 131072 * 9000 = 1,179,648,000; each rank holds half the weights and half the KV.
	// Used per rank = 8e9 + 589,824,000 + 1,572,864 = 8,591,396,864.
	if r.Memory.KVCacheBytes != 1_179_648_000 || r.Memory.UsedBytes != 17_182_793_728 ||
		r.Memory.CapacityBytes != 24_696_061_952 || r.Memory.HeadroomBytes != 7_513_268_224 {
		t.Errorf("memory = %+v", r.Memory)
	}
	// Total headroom is positive, but the 8 GiB rank is 1,462,272 bytes over its limit.
	if r.Fits || r.MaxContext != 8977 || r.TokensPerSec != 0 {
		t.Fatalf("fits/max/tps = %v/%d/%v, want false/8977/0", r.Fits, r.MaxContext, r.TokensPerSec)
	}
	s0, s1 := r.Split[0], r.Split[1]
	if s0.GPU != "small" || s0.Fits || s0.HeadroomBytes != -1_462_272 || s0.CapacityBytes != 8_589_934_592 {
		t.Errorf("small rank = %+v", s0)
	}
	if s1.GPU != "value" || !s1.Fits || s1.HeadroomBytes != 7_514_730_496 || s1.CapacityBytes != 16_106_127_360 {
		t.Errorf("value rank = %+v", s1)
	}
	// KV and weights are split evenly even though the cards differ in size.
	if s0.WeightsBytes != 8_000_000_000 || s1.WeightsBytes != 8_000_000_000 || s0.KVCacheBytes != 589_824_000 || s1.KVCacheBytes != 589_824_000 {
		t.Errorf("uneven tensor-parallel split: %+v / %+v", s0, s1)
	}
	if r.Cheapest == nil || r.Cheapest.GPU != "small" || r.Cheapest.Count != 3 || r.Cheapest.TotalPriceUSD != 300 {
		t.Errorf("cheapest = %+v, want 3x small for $300", r.Cheapest)
	}
}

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

func TestPlanRealCatalogLlama8BOnRTX4090(t *testing.T) {
	t.Parallel()
	cat := DefaultCatalog()
	res, err := Plan(cat, PlanInput{
		ModelID: "llama-3.1-8b", GPUs: []GPUAllocation{{ID: "rtx-4090", Count: 1}},
		Context: 8192, Batch: 1, Quant: "all", MaxGPUs: 8, Options: DefaultOptions(),
	})
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	if res.Setup.CapacityBytes != 25_769_803_776 || res.Setup.TotalPriceUSD != 1700 || res.Setup.Ranks != 1 {
		t.Fatalf("setup = %+v", res.Setup)
	}
	const (
		capBytes = int64(25_769_803_776)
		reserve  = int64(1_288_490_189) // ceil(24 GiB * 5%)
		kv       = int64(1_073_741_824) // 131,072 bytes/token * 8,192
		act      = int64(50_331_648)    // 512 * 4096 * 12 * 2
		overhead = int64(536_870_912)   // 512 MiB
	)
	type row struct {
		id                           string
		fits                         bool
		maxCtx                       int
		tps                          float64
		weights, payload, weightOver int64
		used, total, headroom        int64
		cheapGPU                     string
		cheapCount                   int
		cheapPrice, cheapTPS         float64
	}
	rows := []row{
		// Weights 8,030,261,248 * 2 = 16,060,522,496. Used = W + 1,073,741,824 + 50,331,648 + 536,870,912.
		{"fp16", true, 59765, 58.82948816328287, 16_060_522_496, 16_060_522_496, 0, 17_721_466_880, 19_009_957_069, 6_759_846_707, "rtx-3060", 2, 560, 37.81895667639613},
		// INT8: 8,030,261,248 payload + 62,736,416 groups * 2 = 125,472,832 metadata.
		{"int8", true, 120074, 109.21530219967731, 8_155_734_080, 8_030_261_248, 125_472_832, 9_816_678_464, 11_105_168_653, 14_664_635_123, "rtx-3060", 1, 280, 39.005465071313324},
		// Q4: 4,015,130,624 payload + 62,736,416 groups * 4 = 250,945,664 metadata.
		// Unclamped limit is 149,750 tokens, but the model caps context at 131,072.
		{"q4", true, 131072, 188.7704747348518, 4_266_076_288, 4_015_130_624, 250_945_664, 5_927_020_672, 7_215_510_861, 18_554_292_915, "rtx-3060", 1, 280, 67.4180266910185},
		// Q5: 5,018,913,280 payload + 250,945,664 metadata = 5,269,858,944. Limit 142,091 is clamped.
		{"q5", true, 131072, 158.9002897352572, 5_269_858_944, 5_018_913_280, 250_945_664, 6_930_803_328, 8_219_293_517, 17_550_510_259, "rtx-3060", 1, 280, 56.75010347687757},
	}
	if len(res.Results) != len(rows) {
		t.Fatalf("results = %d, want %d", len(res.Results), len(rows))
	}
	for i, want := range rows {
		got := res.Results[i]
		if got.Quant.ID != want.id || got.Fits != want.fits || got.MaxContext != want.maxCtx || !closeEnough(got.TokensPerSec, want.tps) {
			t.Errorf("%s: id/fits/max/tps = %s/%v/%d/%.12f", want.id, got.Quant.ID, got.Fits, got.MaxContext, got.TokensPerSec)
		}
		m := got.Memory
		if m.WeightsBytes != want.weights || m.WeightsPayloadBytes != want.payload || m.WeightsOverheadBytes != want.weightOver ||
			m.KVCacheBytes != kv || m.ActivationsBytes != act || m.FrameworkOverheadBytes != overhead || m.ReserveBytes != reserve ||
			m.UsedBytes != want.used || m.TotalBytes != want.total || m.CapacityBytes != capBytes || m.HeadroomBytes != want.headroom {
			t.Errorf("%s: memory = %+v, want row %+v", want.id, m, want)
		}
		if len(got.Split) != 1 || got.Split[0].GPU != "rtx-4090" || !got.Split[0].Fits {
			t.Errorf("%s: split = %+v", want.id, got.Split)
		}
		c := got.Cheapest
		if c == nil || c.GPU != want.cheapGPU || c.Count != want.cheapCount || c.TotalPriceUSD != want.cheapPrice {
			t.Errorf("%s: cheapest = %+v, want %s x%d $%.0f", want.id, c, want.cheapGPU, want.cheapCount, want.cheapPrice)
		} else if !closeEnough(c.TokensPerSec, want.cheapTPS) {
			t.Errorf("%s: cheapest tokens/s = %.12f, want %.12f", want.id, c.TokensPerSec, want.cheapTPS)
		}
	}
	if c := res.Results[0].Cheapest; c == nil || c.Count != 2 || !closeEnough(c.TokensPerSec, 37.81895667639613) {
		// Two RTX 3060s: 2*360 GB/s*0.9 / (16,060,522,496 + 1,073,741,824).
		t.Errorf("fp16 cheapest tokens/s = %+v, want 37.81895667639613", c)
	}
	// All cheapest options cost $280 except fp16 ($560); q4 has the highest speed at that price.
	if res.CheapestFit == nil || res.CheapestFit.Quant != "q4" || res.CheapestFit.GPU != "rtx-3060" ||
		res.CheapestFit.Count != 1 || res.CheapestFit.TotalPriceUSD != 280 ||
		!closeEnough(res.CheapestFit.TokensPerSec, 67.4180266910185) {
		t.Errorf("overall cheapest = %+v", res.CheapestFit)
	}
}

func TestPlanRealCatalogQwen32BOnTwoRTX4090(t *testing.T) {
	t.Parallel()
	cat := DefaultCatalog()
	res, err := Plan(cat, PlanInput{
		ModelID: "qwen2.5-32b", GPUs: []GPUAllocation{{ID: "rtx-4090", Count: 2}},
		Context: 32768, Batch: 1, Quant: "all", MaxGPUs: 8, Options: DefaultOptions(),
	})
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	const (
		capTotal = int64(51_539_607_552)
		capRank  = int64(25_769_803_776)
		resTotal = int64(2_576_980_378)
		resRank  = int64(1_288_490_189)
		kv       = int64(8_589_934_592) // 2*2*64 layers*8 KV heads*128 dim * 32,768
		actTotal = int64(125_829_120)
		actRank  = int64(62_914_560)
		ohTotal  = int64(1_073_741_824)
		ohRank   = int64(536_870_912)
	)
	if res.Setup.CapacityBytes != capTotal || res.Setup.TotalPriceUSD != 3400 || res.Setup.Ranks != 2 {
		t.Fatalf("setup = %+v", res.Setup)
	}
	if len(res.Results) != 4 {
		t.Fatalf("results = %d, want 4", len(res.Results))
	}

	// FP16 does not fit: weights 32,763,876,352 * 2 = 65,527,752,704 bytes.
	fp16 := res.Results[0]
	if fp16.Fits || fp16.MaxContext != 0 || fp16.TokensPerSec != 0 {
		t.Fatalf("fp16 fits/max/tps = %v/%d/%v, want false/0/0", fp16.Fits, fp16.MaxContext, fp16.TokensPerSec)
	}
	if fp16.Memory.WeightsBytes != 65_527_752_704 || fp16.Memory.KVCacheBytes != kv || fp16.Memory.ActivationsBytes != actTotal ||
		fp16.Memory.FrameworkOverheadBytes != ohTotal || fp16.Memory.ReserveBytes != resTotal ||
		fp16.Memory.UsedBytes != 75_317_258_240 || fp16.Memory.TotalBytes != 77_894_238_618 ||
		fp16.Memory.CapacityBytes != capTotal || fp16.Memory.HeadroomBytes != -26_354_631_066 {
		t.Errorf("fp16 memory = %+v", fp16.Memory)
	}
	wantRank := RankUsage{
		Rank: 0, GPU: "rtx-4090", WeightsBytes: 32_763_876_352, KVCacheBytes: 4_294_967_296,
		ActivationsBytes: actRank, FrameworkOverheadBytes: ohRank, ReserveBytes: resRank,
		UsedBytes: 37_658_629_120, TotalBytes: 38_947_119_309, CapacityBytes: capRank,
		HeadroomBytes: -13_177_315_533, Fits: false,
	}
	if fp16.Split[0] != wantRank {
		t.Errorf("fp16 rank 0 = %+v, want %+v", fp16.Split[0], wantRank)
	}
	wantRank.Rank = 1
	if fp16.Split[1] != wantRank {
		t.Errorf("fp16 rank 1 = %+v, want %+v", fp16.Split[1], wantRank)
	}

	// INT8, q4 and q5 fit at the full 32,768-token native context.
	type row struct {
		id                     string
		tps                    float64
		weights, payload, meta int64
		used, total, headroom  int64
	}
	rows := []row{
		{"int8", 43.33853212147878, 33_275_811_920, 32_763_876_352, 511_935_568, 43_065_317_456, 45_642_297_834, 5_897_309_718},
		{"q4", 69.79604071729665, 17_405_809_312, 16_381_938_176, 1_023_871_136, 27_195_314_848, 29_772_295_226, 21_767_312_326},
		{"q5", 60.296641033961954, 21_501_293_856, 20_477_422_720, 1_023_871_136, 31_290_799_392, 33_867_779_770, 17_671_827_782},
	}
	for i, want := range rows {
		got := res.Results[i+1]
		if got.Quant.ID != want.id || !got.Fits || got.MaxContext != 32768 || !closeEnough(got.TokensPerSec, want.tps) {
			t.Errorf("%s: id/fits/max/tps = %s/%v/%d/%.12f, want %s/true/32768/%.12f", want.id, got.Quant.ID, got.Fits, got.MaxContext, got.TokensPerSec, want.id, want.tps)
		}
		m := got.Memory
		if m.WeightsBytes != want.weights || m.WeightsPayloadBytes != want.payload || m.WeightsOverheadBytes != want.meta ||
			m.KVCacheBytes != kv || m.ActivationsBytes != actTotal || m.FrameworkOverheadBytes != ohTotal || m.ReserveBytes != resTotal ||
			m.UsedBytes != want.used || m.TotalBytes != want.total || m.HeadroomBytes != want.headroom {
			t.Errorf("%s: memory = %+v, want %+v", want.id, m, want)
		}
		if len(got.Split) != 2 || !got.Split[0].Fits || !got.Split[1].Fits {
			t.Errorf("%s: split = %+v", want.id, got.Split)
		}
	}

	// A 32B q4 model needs three 12 GiB RTX 3060s at this context: 3 * $280 = $840.
	if res.CheapestFit == nil || res.CheapestFit.Quant != "q4" || res.CheapestFit.GPU != "rtx-3060" ||
		res.CheapestFit.Count != 3 || res.CheapestFit.TotalPriceUSD != 840 ||
		!closeEnough(res.CheapestFit.TokensPerSec, 33.651662488696594) {
		t.Errorf("overall cheapest = %+v", res.CheapestFit)
	}
	// Per-format cheapest: fp16 7x3060 ($1,960), int8 4x3060 ($1,120), q4/q5 3x3060 ($840).
	wantCheap := []struct {
		gpu   string
		count int
		price float64
	}{
		{"rtx-3060", 7, 1960},
		{"rtx-3060", 4, 1120},
		{"rtx-3060", 3, 840},
		{"rtx-3060", 3, 840},
	}
	for i, want := range wantCheap {
		c := res.Results[i].Cheapest
		if c == nil || c.GPU != want.gpu || c.Count != want.count || c.TotalPriceUSD != want.price {
			t.Errorf("%s: cheapest = %+v, want %s x%d $%.0f", res.Results[i].Quant.ID, c, want.gpu, want.count, want.price)
		}
	}
}

func TestPlanErrors(t *testing.T) {
	t.Parallel()
	cat := syntheticCatalogForTest(t)
	base := func() PlanInput {
		return PlanInput{
			ModelID: "test-8b", GPUs: []GPUAllocation{{ID: "small", Count: 2}},
			Context: 32, Batch: 1, Quant: "all", MaxGPUs: 4, Options: syntheticOptions(),
		}
	}
	cases := []struct {
		name    string
		cat     *Catalog
		mutate  func(*PlanInput)
		wantErr string
	}{
		{"nil catalog", nil, func(*PlanInput) {}, "catalog is required"},
		{"empty model", cat, func(in *PlanInput) { in.ModelID = "" }, "model is required"},
		{"unknown model", cat, func(in *PlanInput) { in.ModelID = "nope" }, `unknown model "nope" (available: test-8b)`},
		{"zero context", cat, func(in *PlanInput) { in.Context = 0 }, "context must be between 1 and 32768 for test-8b"},
		{"negative context", cat, func(in *PlanInput) { in.Context = -5 }, "context must be between 1 and 32768"},
		{"context above model limit", cat, func(in *PlanInput) { in.Context = 32769 }, "context must be between 1 and 32768"},
		{"zero batch", cat, func(in *PlanInput) { in.Batch = 0 }, "batch must be between 1 and 256"},
		{"batch too high", cat, func(in *PlanInput) { in.Batch = 257 }, "batch must be between 1 and 256"},
		{"no GPUs", cat, func(in *PlanInput) { in.GPUs = nil }, "gpus must contain at least one GPU"},
		{"empty GPU id", cat, func(in *PlanInput) { in.GPUs = []GPUAllocation{{ID: "", Count: 1}} }, "gpus[0].id is required"},
		{"unknown GPU", cat, func(in *PlanInput) { in.GPUs = []GPUAllocation{{ID: "nope", Count: 1}} }, `gpus[0]: unknown GPU "nope" (available: small, mid, value, big)`},
		{"zero GPU count", cat, func(in *PlanInput) { in.GPUs = []GPUAllocation{{ID: "small", Count: 0}} }, "count must be at least 1"},
		{"negative GPU count", cat, func(in *PlanInput) { in.GPUs = []GPUAllocation{{ID: "small", Count: -1}} }, "count must be at least 1"},
		{"too many ranks", cat, func(in *PlanInput) { in.GPUs = []GPUAllocation{{ID: "small", Count: 257}} }, "more than 256 ranks"},
		{"empty candidate id", cat, func(in *PlanInput) { in.Candidates = []string{""} }, "candidates[0] is empty"},
		{"unknown candidate", cat, func(in *PlanInput) { in.Candidates = []string{"mid", "nope"} }, `candidates[1]: unknown GPU "nope"`},
		{"zero max GPUs", cat, func(in *PlanInput) { in.MaxGPUs = 0 }, "max_gpus must be between 1 and 64"},
		{"max GPUs too high", cat, func(in *PlanInput) { in.MaxGPUs = 65 }, "max_gpus must be between 1 and 64"},
		{"unknown quant", cat, func(in *PlanInput) { in.Quant = "q8" }, `unknown quant "q8" (available: all, fp16, int8, q4, q5)`},
		{"negative reserve", cat, func(in *PlanInput) { in.Options.ReservePercent = -1 }, "options.reserve_percent"},
		{"zero TP efficiency", cat, func(in *PlanInput) { in.Options.TPEfficiency = 0 }, "options.tp_efficiency"},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			in := base()
			tc.mutate(&in)
			res, err := Plan(tc.cat, in)
			if err == nil {
				t.Fatalf("expected error containing %q, got result %+v", tc.wantErr, res)
			}
			if res != nil {
				t.Fatalf("result should be nil on error, got %+v", res)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error %q does not contain %q", err.Error(), tc.wantErr)
			}
		})
	}
}

func TestPlanJSONContractAndRoundTrip(t *testing.T) {
	t.Parallel()
	cat := syntheticCatalogForTest(t)
	res, err := Plan(cat, PlanInput{
		ModelID: "test-8b", GPUs: []GPUAllocation{{ID: "small", Count: 2}},
		Context: 32, Batch: 1, Quant: "all", MaxGPUs: 4, Options: syntheticOptions(),
	})
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	data, err := json.Marshal(res)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if !json.Valid(data) {
		t.Fatal("marshaled plan is not valid JSON")
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatalf("unmarshal object: %v", err)
	}
	for _, key := range []string{"schema_version", "model", "request", "setup", "results", "cheapest_fit"} {
		if _, ok := raw[key]; !ok {
			t.Errorf("top-level JSON key %q is missing", key)
		}
	}
	var rawResults []map[string]json.RawMessage
	if err := json.Unmarshal(raw["results"], &rawResults); err != nil {
		t.Fatalf("unmarshal results: %v", err)
	}
	for i, rr := range rawResults {
		for _, key := range []string{"quant", "fits", "max_context", "tokens_per_sec", "tokens_per_sec_per_sequence", "memory", "split", "cheapest"} {
			if _, ok := rr[key]; !ok {
				t.Errorf("result %d JSON key %q is missing", i, key)
			}
		}
		var mem map[string]json.RawMessage
		if err := json.Unmarshal(rr["memory"], &mem); err != nil {
			t.Fatalf("unmarshal memory: %v", err)
		}
		for _, key := range []string{"weights_bytes", "weights_payload_bytes", "weights_overhead_bytes", "kv_cache_bytes", "activations_bytes", "framework_overhead_bytes", "reserve_bytes", "used_bytes", "total_bytes", "capacity_bytes", "headroom_bytes"} {
			if _, ok := mem[key]; !ok {
				t.Errorf("result %d memory key %q is missing", i, key)
			}
		}
	}
	var got PlanResult
	if err := json.Unmarshal(data, &got); err != nil {
		t.Fatalf("unmarshal plan: %v", err)
	}
	if !reflect.DeepEqual(&got, res) {
		t.Errorf("round trip changed the plan\n got: %+v\nwant: %+v", got, res)
	}

	// With no fitting candidate set, both cheapest fields encode as JSON null.
	noFit, err := Plan(cat, PlanInput{
		ModelID: "test-8b", GPUs: []GPUAllocation{{ID: "small", Count: 2}},
		Context: 32, Batch: 1, Quant: "fp16", Candidates: []string{"mid"}, MaxGPUs: 1, Options: syntheticOptions(),
	})
	if err != nil {
		t.Fatalf("Plan with no fit: %v", err)
	}
	data, err = json.Marshal(noFit)
	if err != nil {
		t.Fatalf("marshal no-fit plan: %v", err)
	}
	raw = nil
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatalf("unmarshal no-fit plan: %v", err)
	}
	if string(raw["cheapest_fit"]) != "null" {
		t.Errorf("cheapest_fit = %s, want null", raw["cheapest_fit"])
	}
	rawResults = nil
	if err := json.Unmarshal(raw["results"], &rawResults); err != nil {
		t.Fatalf("unmarshal no-fit results: %v", err)
	}
	if string(rawResults[0]["cheapest"]) != "null" {
		t.Errorf("results[0].cheapest = %s, want null", rawResults[0]["cheapest"])
	}
}
