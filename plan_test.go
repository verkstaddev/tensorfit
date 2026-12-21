package tensorfit

import (
	"math"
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
	model := cat.Models()[0]
	q, _ := cat.Quant("fp16")
	gpus := cat.GPUs()
	ranks := []GPU{gpus[0], gpus[0]}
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
	model := cat.Models()[0]
	q, _ := cat.Quant("fp16")
	gpus := cat.GPUs()
	ranks := []GPU{gpus[0], gpus[0]}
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
