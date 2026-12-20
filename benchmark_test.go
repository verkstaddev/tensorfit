package tensorfit

import "testing"

var benchmarkResult *PlanResult

func BenchmarkPlanLlama8BOnRTX4090(b *testing.B) {
	cat := DefaultCatalog()
	in := PlanInput{
		ModelID: "llama-3.1-8b",
		GPUs:    []GPUAllocation{{ID: "rtx-4090", Count: 1}},
		Context: 8192,
		Batch:   1,
		Quant:   "all",
		MaxGPUs: 8,
		Options: DefaultOptions(),
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		res, err := Plan(cat, in)
		if err != nil {
			b.Fatal(err)
		}
		benchmarkResult = res
	}
}

func BenchmarkPlanQwen32BOnTwoRTX4090(b *testing.B) {
	cat := DefaultCatalog()
	in := PlanInput{
		ModelID: "qwen2.5-32b",
		GPUs:    []GPUAllocation{{ID: "rtx-4090", Count: 2}},
		Context: 32768,
		Batch:   1,
		Quant:   "all",
		MaxGPUs: 8,
		Options: DefaultOptions(),
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		res, err := Plan(cat, in)
		if err != nil {
			b.Fatal(err)
		}
		benchmarkResult = res
	}
}
