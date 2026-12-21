package tensorfit

import (
	"math"
	"testing"
)

func TestWeightsFor(t *testing.T) {
	t.Parallel()
	fp16 := Quant{ID: "fp16", Bits: 16}
	int8 := Quant{ID: "int8", Bits: 8, GroupSize: 128, ScaleBytes: 2}
	q4 := Quant{ID: "q4", Bits: 4, GroupSize: 128, ScaleBytes: 2, ZeroBytes: 2}
	q5 := Quant{ID: "q5", Bits: 5, GroupSize: 128, ScaleBytes: 2, ZeroBytes: 2}
	q4g32 := Quant{ID: "q4g32", Bits: 4, GroupSize: 32, ScaleBytes: 2, ZeroBytes: 2}
	q3g4 := Quant{ID: "q3g4", Bits: 3, GroupSize: 4, ScaleBytes: 2, ZeroBytes: 1}

	cases := []struct {
		name     string
		params   int64
		quant    Quant
		payload  int64
		overhead int64
		total    int64
	}{
		// 8e9 parameters, 2 bytes each.
		{"fp16 8B", 8_000_000_000, fp16, 16_000_000_000, 0, 16_000_000_000},
		// 8e9 * 1 byte payload; 62.5e6 groups * 2 bytes scale.
		{"int8 8B", 8_000_000_000, int8, 8_000_000_000, 125_000_000, 8_125_000_000},
		// 8e9 * 0.5 byte payload; 62.5e6 groups * 4 bytes (scale and zero).
		{"q4 8B", 8_000_000_000, q4, 4_000_000_000, 250_000_000, 4_250_000_000},
		// 8e9 * 5/8 byte payload; same 4 bytes of metadata per 128 weights.
		{"q5 8B", 8_000_000_000, q5, 5_000_000_000, 250_000_000, 5_250_000_000},
		// Group 32: 250e6 groups * 4 bytes adds 1e9 bytes, so 5 bits per weight.
		{"q4 group 32", 8_000_000_000, q4g32, 4_000_000_000, 1_000_000_000, 5_000_000_000},
		// Partial groups still store full metadata. 10 weights: 5 payload bytes + 1 group.
		{"q4 partial group", 10, q4, 5, 4, 9},
		// 7 weights, 3 bits: ceil(21/8) = 3 payload bytes; 2 groups * 3 bytes.
		{"q3 partial groups", 7, q3g4, 3, 6, 9},
		// 9 fp16 weights need 18 bytes exactly.
		{"fp16 odd count", 9, fp16, 18, 0, 18},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := weightsFor(tc.params, tc.quant)
			if got.PayloadBytes != tc.payload || got.OverheadBytes != tc.overhead || got.TotalBytes != tc.total {
				t.Fatalf("weightsFor(%d, %s) = %+v, want payload=%d overhead=%d total=%d",
					tc.params, tc.quant.ID, got, tc.payload, tc.overhead, tc.total)
			}
			if got.PayloadBytes+got.OverheadBytes != got.TotalBytes {
				t.Fatalf("total %d does not equal payload %d + overhead %d", got.TotalBytes, got.PayloadBytes, got.OverheadBytes)
			}
		})
	}
}

func TestQuantEffectiveBits(t *testing.T) {
	t.Parallel()
	cases := []struct {
		q    Quant
		want float64
	}{
		{Quant{Bits: 16}, 16},
		{Quant{Bits: 8, GroupSize: 128, ScaleBytes: 2}, 8.125},
		{Quant{Bits: 4, GroupSize: 128, ScaleBytes: 2, ZeroBytes: 2}, 4.25},
		{Quant{Bits: 5, GroupSize: 128, ScaleBytes: 2, ZeroBytes: 2}, 5.25},
		{Quant{Bits: 4, GroupSize: 32, ScaleBytes: 2, ZeroBytes: 2}, 5},
	}
	for _, tc := range cases {
		if got := tc.q.EffectiveBits(); math.Abs(got-tc.want) > 1e-12 {
			t.Errorf("EffectiveBits(%+v) = %v, want %v", tc.q, got, tc.want)
		}
	}
}

func TestKVCacheBytes(t *testing.T) {
	t.Parallel()
	llama := Model{Layers: 32, KVHeads: 8, HeadDim: 128}
	hybrid := Model{Layers: 10, KVHeads: 2, HeadDim: 64, SlidingWindow: 1024, LocalLayers: 4}
	gemma := Model{Layers: 46, KVHeads: 16, HeadDim: 128, SlidingWindow: 4096, LocalLayers: 23}

	cases := []struct {
		name    string
		model   Model
		context int
		batch   int
		want    int64
	}{
		// Per token: 2 (K,V) * 2 bytes * 32 layers * 8 heads * 128 dim = 131072.
		{"llama 4096 batch 1", llama, 4096, 1, 536_870_912},
		{"llama 4096 batch 4", llama, 4096, 4, 2_147_483_648},
		{"llama 1 batch 1", llama, 1, 1, 131_072},
		// 512 bytes per token per layer. Local: 4*1024, global: 6*2048. Total 16384 layer-tokens.
		{"hybrid beyond window", hybrid, 2048, 1, 8_388_608},
		{"hybrid beyond window batch 3", hybrid, 2048, 3, 25_165_824},
		// Before the window fills, local layers equal global layers: 10*512 layer-tokens.
		{"hybrid inside window", hybrid, 512, 1, 2_621_440},
		// 8192 bytes per layer-token. 23*4096 local + 23*8192 global = 282624 layer-tokens.
		{"gemma 27b full context", gemma, 8192, 1, 2_315_255_808},
		// At 4096 both layer types hold 4096 tokens: 46*4096*8192.
		{"gemma 27b at window", gemma, 4096, 1, 1_543_503_872},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := kvCacheBytes(tc.model, tc.context, tc.batch); got != tc.want {
				t.Fatalf("kvCacheBytes = %d, want %d", got, tc.want)
			}
		})
	}
}

func TestActivationBytes(t *testing.T) {
	t.Parallel()
	m := Model{HiddenSize: 4096}
	cases := []struct {
		name    string
		context int
		batch   int
		opts    Options
		want    int64
	}{
		// Chunk caps the pass at 512 tokens: 512*4096*12*2.
		{"chunk capped batch 1", 8192, 1, Options{PrefillChunk: 512, ActivationElementsPerHidden: 12}, 50_331_648},
		// Short context: 2*128*4096*12*2.
		{"short context batch 2", 128, 2, Options{PrefillChunk: 512, ActivationElementsPerHidden: 12}, 25_165_824},
		// Batch 2 fills the 512-token chunk with 2*512 tokens.
		{"chunk capped batch 2", 4096, 2, Options{PrefillChunk: 512, ActivationElementsPerHidden: 12}, 100_663_296},
		// Fractional factor rounds up: 1*512*4096*11.5*2 = 48234496 exactly.
		{"fractional factor", 512, 1, Options{PrefillChunk: 512, ActivationElementsPerHidden: 11.5}, 48_234_496},
		// 512*4096*1.001*2 = 4,197,?; rounded up, so check that result is at least ceil.
		{"rounds up", 512, 1, Options{PrefillChunk: 512, ActivationElementsPerHidden: 1.001}, int64(math.Ceil(512 * 4096 * 1.001 * 2))},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := activationBytes(m, tc.context, tc.batch, tc.opts); got != tc.want {
				t.Fatalf("activationBytes = %d, want %d", got, tc.want)
			}
		})
	}
}

func TestReserveBytes(t *testing.T) {
	t.Parallel()
	cases := []struct {
		capacity int64
		percent  float64
		want     int64
	}{
		{0, 5, 0},
		{1000, 0, 0},
		{1000, 5, 50},
		{1001, 5, 51},              // 50.05 rounds up
		{1 << 30, 10, 107_374_183}, // 107,374,182.4 rounds up
		{12345, 100, 12345},
	}
	for _, tc := range cases {
		if got := reserveBytes(tc.capacity, tc.percent); got != tc.want {
			t.Errorf("reserveBytes(%d, %v) = %d, want %d", tc.capacity, tc.percent, got, tc.want)
		}
	}
}

func TestSplitEven(t *testing.T) {
	t.Parallel()
	cases := []struct {
		total int64
		n     int
		want  []int64
	}{
		{10, 3, []int64{4, 3, 3}},
		{2, 4, []int64{1, 1, 0, 0}},
		{0, 3, []int64{0, 0, 0}},
		{5, 1, []int64{5}},
		{100, 5, []int64{20, 20, 20, 20, 20}},
	}
	for _, tc := range cases {
		var sum int64
		for rank := 0; rank < tc.n; rank++ {
			got := splitEven(tc.total, rank, tc.n)
			if got != tc.want[rank] {
				t.Errorf("splitEven(%d, %d, %d) = %d, want %d", tc.total, rank, tc.n, got, tc.want[rank])
			}
			sum += got
		}
		if sum != tc.total {
			t.Errorf("splitEven parts for %d/%d sum to %d", tc.total, tc.n, sum)
		}
	}
}

func TestValidateOptions(t *testing.T) {
	t.Parallel()
	valid := DefaultOptions()
	zeroReserve := valid
	zeroReserve.ReservePercent = 0
	maxReserve := valid
	maxReserve.ReservePercent = 50
	zeroOverhead := valid
	zeroOverhead.FrameworkOverheadMiB = 0
	maxChunk := valid
	maxChunk.PrefillChunk = maxPrefillChunk
	unitTP := valid
	unitTP.TPEfficiency = 1

	check := func(name string, o Options, wantErr bool) {
		t.Helper()
		err := ValidateOptions(o)
		if wantErr && err == nil {
			t.Errorf("%s: expected an error", name)
		}
		if !wantErr && err != nil {
			t.Errorf("%s: unexpected error: %v", name, err)
		}
	}
	check("defaults", valid, false)
	check("zero reserve", zeroReserve, false)
	check("max reserve", maxReserve, false)
	check("zero overhead", zeroOverhead, false)
	check("max prefill chunk", maxChunk, false)
	check("unit tp efficiency", unitTP, false)

	bad := func(name string, mutate func(*Options)) {
		t.Helper()
		o := DefaultOptions()
		mutate(&o)
		check(name, o, true)
	}
	bad("negative reserve", func(o *Options) { o.ReservePercent = -0.1 })
	bad("reserve too high", func(o *Options) { o.ReservePercent = 50.1 })
	bad("reserve NaN", func(o *Options) { o.ReservePercent = math.NaN() })
	bad("reserve Inf", func(o *Options) { o.ReservePercent = math.Inf(1) })
	bad("negative overhead", func(o *Options) { o.FrameworkOverheadMiB = -1 })
	bad("overhead too high", func(o *Options) { o.FrameworkOverheadMiB = maxOverheadMiB + 1 })
	bad("zero prefill", func(o *Options) { o.PrefillChunk = 0 })
	bad("prefill too high", func(o *Options) { o.PrefillChunk = maxPrefillChunk + 1 })
	bad("activation too low", func(o *Options) { o.ActivationElementsPerHidden = 0.99 })
	bad("activation too high", func(o *Options) { o.ActivationElementsPerHidden = 128.1 })
	bad("activation NaN", func(o *Options) { o.ActivationElementsPerHidden = math.NaN() })
	bad("tp zero", func(o *Options) { o.TPEfficiency = 0 })
	bad("tp too low", func(o *Options) { o.TPEfficiency = 0.09 })
	bad("tp subnormal", func(o *Options) { o.TPEfficiency = 5e-324 })
	bad("tp negative", func(o *Options) { o.TPEfficiency = -0.1 })
	bad("tp above one", func(o *Options) { o.TPEfficiency = 1.01 })
	bad("tp Inf", func(o *Options) { o.TPEfficiency = math.Inf(1) })
}
