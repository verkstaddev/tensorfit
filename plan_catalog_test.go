package tensorfit

import "testing"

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
