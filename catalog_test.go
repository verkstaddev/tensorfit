package tensorfit

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestDefaultCatalog(t *testing.T) {
	t.Parallel()
	cat, err := LoadCatalog(embeddedModels, embeddedGPUs, embeddedQuants)
	if err != nil {
		t.Fatalf("embedded catalog does not load: %v", err)
	}
	if len(cat.Models()) != 6 || len(cat.GPUs()) != 13 || len(cat.Quants()) != 4 {
		t.Fatalf("catalog sizes = %d models, %d GPUs, %d quants; want 6, 13, 4", len(cat.Models()), len(cat.GPUs()), len(cat.Quants()))
	}

	modelChecks := []struct {
		id             string
		parameters     int64
		layers         int
		hidden, kv     int
		heads, headDim int
		vocab, maxCtx  int
		window, local  int
	}{
		// Model configs were checked against the published config.json files.
		{"llama-3.1-8b", 8_030_261_248, 32, 4096, 8, 32, 128, 128256, 131072, 0, 0},
		{"qwen2.5-7b", 7_615_616_512, 28, 3584, 4, 28, 128, 152064, 32768, 0, 0},
		{"mistral-7b-v0.3", 7_248_023_552, 32, 4096, 8, 32, 128, 32768, 32768, 0, 0},
		{"gemma-2-27b", 27_227_128_320, 46, 4608, 16, 32, 128, 256000, 8192, 4096, 23},
		{"qwen2.5-32b", 32_763_876_352, 64, 5120, 8, 40, 128, 152064, 32768, 0, 0},
		{"llama-3.3-70b", 70_553_706_496, 80, 8192, 8, 64, 128, 128256, 131072, 0, 0},
	}
	for _, want := range modelChecks {
		m, ok := cat.Model(want.id)
		if !ok {
			t.Fatalf("model %q is missing", want.id)
		}
		if m.Parameters != want.parameters || m.Layers != want.layers || m.HiddenSize != want.hidden ||
			m.KVHeads != want.kv || m.AttentionHeads != want.heads || m.HeadDim != want.headDim ||
			m.VocabSize != want.vocab || m.MaxContext != want.maxCtx || m.SlidingWindow != want.window ||
			m.LocalLayers != want.local {
			t.Errorf("model %s = %+v, not the expected configuration", want.id, m)
		}
	}

	gpuChecks := []struct {
		id        string
		vramMiB   int64
		bandwidth float64
		class     string
		price     float64
	}{
		{"rtx-3060", 12288, 360, "consumer", 280},
		{"rtx-4060-ti-16gb", 16384, 288, "consumer", 450},
		{"rtx-3090", 24576, 936, "consumer", 750},
		{"rtx-4090", 24576, 1008, "consumer", 1700},
		{"rtx-5090", 32768, 1792, "consumer", 2200},
		{"l4", 24576, 300, "datacenter", 2500},
		{"rtx-a6000", 49152, 768, "workstation", 4500},
		{"l40s", 49152, 864, "datacenter", 8000},
		{"a100-40gb", 40960, 1555, "datacenter", 7000},
		{"a100-80gb", 81920, 2039, "datacenter", 15000},
		{"h100-80gb", 81920, 3350, "datacenter", 27000},
		{"h200-141gb", 144384, 4800, "datacenter", 32000},
		{"mi300x-192gb", 196608, 5300, "datacenter", 20000},
	}
	for _, want := range gpuChecks {
		g, ok := cat.GPU(want.id)
		if !ok {
			t.Fatalf("GPU %q is missing", want.id)
		}
		if g.VRAMMiB != want.vramMiB || g.MemoryBandwidthGBs != want.bandwidth || g.ComputeClass != want.class || g.PriceUSD != want.price {
			t.Errorf("GPU %s = %+v, not the expected specification", want.id, g)
		}
	}

	quantChecks := map[string]float64{"fp16": 16, "int8": 8.125, "q4": 4.25, "q5": 5.25}
	for id, bits := range quantChecks {
		q, ok := cat.Quant(id)
		if !ok {
			t.Fatalf("quant %q is missing", id)
		}
		if q.EffectiveBits() != bits {
			t.Errorf("quant %s effective bits = %v, want %v", id, q.EffectiveBits(), bits)
		}
	}

	if _, ok := cat.Model("nope"); ok {
		t.Error("Model(nope) should not be found")
	}
	if _, ok := cat.GPU("nope"); ok {
		t.Error("GPU(nope) should not be found")
	}
	if _, ok := cat.Quant("nope"); ok {
		t.Error("Quant(nope) should not be found")
	}
}

func TestDefaultCatalogIsFresh(t *testing.T) {
	t.Parallel()
	a := DefaultCatalog()
	b := DefaultCatalog()
	ma := a.Models()
	ma[0].Parameters = 1
	if a.Models()[0].Parameters == 1 || b.Models()[0].Parameters == 1 {
		t.Fatal("Models accessor must return a copy")
	}
	ga := a.GPUs()
	ga[0].PriceUSD = 1
	if a.GPUs()[0].PriceUSD == 1 || b.GPUs()[0].PriceUSD == 1 {
		t.Fatal("GPUs accessor must return a copy")
	}
}

const (
	minimalModelsJSON = `{
  "schema_version": 1,
  "models": [{
    "id": "m", "name": "Model", "parameters": 1000, "layers": 2, "hidden_size": 64,
    "attention_heads": 4, "kv_heads": 2, "head_dim": 32, "vocab_size": 100, "max_context": 128
  }]
}`
	minimalGPUsJSON = `{
  "schema_version": 1,
  "gpus": [{
    "id": "g", "name": "GPU", "vram_mib": 1024, "memory_bandwidth_gbs": 100,
    "compute_class": "consumer", "price_usd": 100
  }]
}`
	minimalQuantsJSON = `{
  "schema_version": 1,
  "quants": [{
    "id": "q4", "name": "4-bit", "bits": 4, "group_size": 128, "scale_bytes": 2, "zero_bytes": 2
  }]
}`
)

func TestLoadCatalogValidation(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name    string
		models  string
		gpus    string
		quants  string
		wantErr string
	}{
		{"valid minimal", minimalModelsJSON, minimalGPUsJSON, minimalQuantsJSON, ""},
		{"model syntax", `{"schema_version":1,"models":[}`, minimalGPUsJSON, minimalQuantsJSON, "models:"},
		{"model unknown field", strings.Replace(minimalModelsJSON, `"models": [{`, `"models": [{"bogus": 1,`, 1), minimalGPUsJSON, minimalQuantsJSON, "unknown field"},
		{"model trailing data", minimalModelsJSON + ` {}`, minimalGPUsJSON, minimalQuantsJSON, "trailing"},
		{"model schema missing", strings.Replace(minimalModelsJSON, `"schema_version": 1,`, ``, 1), minimalGPUsJSON, minimalQuantsJSON, "schema_version 0"},
		{"model schema two", strings.Replace(minimalModelsJSON, `"schema_version": 1`, `"schema_version": 2`, 1), minimalGPUsJSON, minimalQuantsJSON, "schema_version 2"},
		{"no models", `{"schema_version":1,"models":[]}`, minimalGPUsJSON, minimalQuantsJSON, "at least one model"},
		{"no gpus", minimalModelsJSON, `{"schema_version":1,"gpus":[]}`, minimalQuantsJSON, "at least one GPU"},
		{"no quants", minimalModelsJSON, minimalGPUsJSON, `{"schema_version":1,"quants":[]}`, "at least one quant"},
		{"gpu syntax", minimalModelsJSON, `{`, minimalQuantsJSON, "gpus:"},
		{"gpu unknown field", minimalModelsJSON, strings.Replace(minimalGPUsJSON, `"gpus": [{`, `"gpus": [{"bogus": 1,`, 1), minimalQuantsJSON, "unknown field"},
		{"gpu trailing data", minimalModelsJSON, minimalGPUsJSON + ` []`, minimalQuantsJSON, "trailing"},
		{"quant syntax", minimalModelsJSON, minimalGPUsJSON, `[]`, "quants:"},
		{"quant trailing", minimalModelsJSON, minimalGPUsJSON, minimalQuantsJSON + `{}`, "trailing"},
		{"quant reserved id", minimalModelsJSON, minimalGPUsJSON, strings.Replace(minimalQuantsJSON, `"id": "q4"`, `"id": "all"`, 1), `quant id "all" is reserved`},
		{"model bad id", strings.Replace(minimalModelsJSON, `"id": "m"`, `"id": "Bad ID"`, 1), minimalGPUsJSON, minimalQuantsJSON, "model id must match"},
		{"model empty name", strings.Replace(minimalModelsJSON, `"name": "Model"`, `"name": " "`, 1), minimalGPUsJSON, minimalQuantsJSON, "name is required"},
		{"model zero parameters", strings.Replace(minimalModelsJSON, `"parameters": 1000`, `"parameters": 0`, 1), minimalGPUsJSON, minimalQuantsJSON, "parameters must be"},
		{"model parameters too large", strings.Replace(minimalModelsJSON, `"parameters": 1000`, `"parameters": 100000000000000`, 1), minimalGPUsJSON, minimalQuantsJSON, "parameters must be"},
		{"model zero layers", strings.Replace(minimalModelsJSON, `"layers": 2`, `"layers": 0`, 1), minimalGPUsJSON, minimalQuantsJSON, "layers must be"},
		{"model hidden too large", strings.Replace(minimalModelsJSON, `"hidden_size": 64`, `"hidden_size": 100001`, 1), minimalGPUsJSON, minimalQuantsJSON, "hidden_size must be"},
		{"model zero heads", strings.Replace(minimalModelsJSON, `"attention_heads": 4`, `"attention_heads": 0`, 1), minimalGPUsJSON, minimalQuantsJSON, "attention_heads must be"},
		{"model kv above attention", strings.Replace(minimalModelsJSON, `"kv_heads": 2`, `"kv_heads": 5`, 1), minimalGPUsJSON, minimalQuantsJSON, "kv_heads cannot exceed"},
		{"model zero kv", strings.Replace(minimalModelsJSON, `"kv_heads": 2`, `"kv_heads": 0`, 1), minimalGPUsJSON, minimalQuantsJSON, "kv_heads must be"},
		{"model zero head dim", strings.Replace(minimalModelsJSON, `"head_dim": 32`, `"head_dim": 0`, 1), minimalGPUsJSON, minimalQuantsJSON, "head_dim must be"},
		{"model zero vocab", strings.Replace(minimalModelsJSON, `"vocab_size": 100`, `"vocab_size": 0`, 1), minimalGPUsJSON, minimalQuantsJSON, "vocab_size must be"},
		{"model zero context", strings.Replace(minimalModelsJSON, `"max_context": 128`, `"max_context": 0`, 1), minimalGPUsJSON, minimalQuantsJSON, "max_context must be"},
		{"model window without local", strings.Replace(minimalModelsJSON, `"max_context": 128`, `"max_context": 128, "sliding_window": 64`, 1), minimalGPUsJSON, minimalQuantsJSON, "sliding_window requires local_layers"},
		{"model local without window", strings.Replace(minimalModelsJSON, `"max_context": 128`, `"max_context": 128, "local_layers": 1`, 1), minimalGPUsJSON, minimalQuantsJSON, "local_layers requires"},
		{"model local above layers", strings.Replace(minimalModelsJSON, `"max_context": 128`, `"max_context": 128, "local_layers": 3, "sliding_window": 64`, 1), minimalGPUsJSON, minimalQuantsJSON, "local_layers must be"},
		{"model window above max context", strings.Replace(minimalModelsJSON, `"max_context": 128`, `"max_context": 128, "local_layers": 1, "sliding_window": 4000001`, 1), minimalGPUsJSON, minimalQuantsJSON, "sliding_window must be at most"},
		{"duplicate model", strings.Replace(minimalModelsJSON, `"models": [{`, `"models": [{"id": "m", "name": "Model", "parameters": 1000, "layers": 2, "hidden_size": 64, "attention_heads": 4, "kv_heads": 2, "head_dim": 32, "vocab_size": 100, "max_context": 128}, {`, 1), minimalGPUsJSON, minimalQuantsJSON, "duplicate id"},
		{"gpu bad id", minimalModelsJSON, strings.Replace(minimalGPUsJSON, `"id": "g"`, `"id": "G"`, 1), minimalQuantsJSON, "gpu id must match"},
		{"gpu empty name", minimalModelsJSON, strings.Replace(minimalGPUsJSON, `"name": "GPU"`, `"name": ""`, 1), minimalQuantsJSON, "name is required"},
		{"gpu zero vram", minimalModelsJSON, strings.Replace(minimalGPUsJSON, `"vram_mib": 1024`, `"vram_mib": 0`, 1), minimalQuantsJSON, "vram_mib must be"},
		{"gpu zero bandwidth", minimalModelsJSON, strings.Replace(minimalGPUsJSON, `"memory_bandwidth_gbs": 100`, `"memory_bandwidth_gbs": 0`, 1), minimalQuantsJSON, "memory_bandwidth_gbs must be"},
		{"gpu empty class", minimalModelsJSON, strings.Replace(minimalGPUsJSON, `"compute_class": "consumer"`, `"compute_class": " "`, 1), minimalQuantsJSON, "compute_class is required"},
		{"gpu negative price", minimalModelsJSON, strings.Replace(minimalGPUsJSON, `"price_usd": 100`, `"price_usd": -1`, 1), minimalQuantsJSON, "price_usd must be"},
		{"duplicate gpu", minimalModelsJSON, strings.Replace(minimalGPUsJSON, `"gpus": [{`, `"gpus": [{"id": "g", "name": "GPU", "vram_mib": 1024, "memory_bandwidth_gbs": 100, "compute_class": "consumer", "price_usd": 100}, {`, 1), minimalQuantsJSON, "duplicate id"},
		{"quant bad id", minimalModelsJSON, minimalGPUsJSON, strings.Replace(minimalQuantsJSON, `"id": "q4"`, `"id": "Q4"`, 1), "quant id must match"},
		{"quant zero bits", minimalModelsJSON, minimalGPUsJSON, strings.Replace(minimalQuantsJSON, `"bits": 4`, `"bits": 0`, 1), "bits must be"},
		{"quant bits too high", minimalModelsJSON, minimalGPUsJSON, strings.Replace(minimalQuantsJSON, `"bits": 4`, `"bits": 65`, 1), "bits must be"},
		{"quant group zero with metadata", minimalModelsJSON, minimalGPUsJSON, strings.Replace(minimalQuantsJSON, `"group_size": 128`, `"group_size": 0`, 1), "group_size 0 requires"},
		{"quant negative group", minimalModelsJSON, minimalGPUsJSON, strings.Replace(minimalQuantsJSON, `"group_size": 128`, `"group_size": -1`, 1), "group_size must be"},
		{"quant negative metadata", minimalModelsJSON, minimalGPUsJSON, strings.Replace(minimalQuantsJSON, `"scale_bytes": 2`, `"scale_bytes": -1`, 1), "scale_bytes and zero_bytes"},
		{"duplicate quant", minimalModelsJSON, minimalGPUsJSON, strings.Replace(minimalQuantsJSON, `"quants": [{`, `"quants": [{"id": "q4", "name": "4-bit", "bits": 4, "group_size": 128, "scale_bytes": 2, "zero_bytes": 2}, {`, 1), "duplicate id"},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, err := LoadCatalog([]byte(tc.models), []byte(tc.gpus), []byte(tc.quants))
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("expected error containing %q", tc.wantErr)
			}
			if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error %q does not contain %q", err.Error(), tc.wantErr)
			}
		})
	}
}

func TestLoadCatalogFromPaths(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "models.json")
	custom := strings.Replace(minimalModelsJSON, `"id": "m"`, `"id": "custom-model"`, 1)
	if err := os.WriteFile(modelPath, []byte(custom), 0o600); err != nil {
		t.Fatal(err)
	}

	cat, err := LoadCatalogFromPaths(modelPath, "", "")
	if err != nil {
		t.Fatalf("LoadCatalogFromPaths: %v", err)
	}
	if len(cat.Models()) != 1 || cat.Models()[0].ID != "custom-model" {
		t.Fatalf("custom model not loaded: %+v", cat.Models())
	}
	// Empty paths keep the embedded GPU and quant catalogs.
	if len(cat.GPUs()) != 13 || len(cat.Quants()) != 4 {
		t.Fatalf("fallback catalogs not used: %d GPUs, %d quants", len(cat.GPUs()), len(cat.Quants()))
	}

	def, err := LoadCatalogFromPaths("", "", "")
	if err != nil {
		t.Fatalf("embedded paths: %v", err)
	}
	if len(def.Models()) != 6 {
		t.Fatalf("embedded models = %d, want 6", len(def.Models()))
	}
	if _, err := LoadCatalogFromPaths(filepath.Join(dir, "missing.json"), "", ""); err == nil || !strings.Contains(err.Error(), "read model catalog") {
		t.Fatalf("missing file error = %v", err)
	}
	if _, err := LoadCatalogFromPaths(modelPath, filepath.Join(dir, "missing.json"), ""); err == nil || !strings.Contains(err.Error(), "read GPU catalog") {
		t.Fatalf("missing GPU file error = %v", err)
	}
	if _, err := LoadCatalogFromPaths(modelPath, "", filepath.Join(dir, "missing.json")); err == nil || !strings.Contains(err.Error(), "read quant catalog") {
		t.Fatalf("missing quant file error = %v", err)
	}
}

func TestParseGPUAllocations(t *testing.T) {
	t.Parallel()
	valid := []struct {
		spec string
		want []GPUAllocation
	}{
		{"rtx-4090", []GPUAllocation{{"rtx-4090", 1}}},
		{" rtx-4090 , rtx-4090 ", []GPUAllocation{{"rtx-4090", 1}, {"rtx-4090", 1}}},
		{"rtx-3090:2,rtx-4090", []GPUAllocation{{"rtx-3090", 2}, {"rtx-4090", 1}}},
		{"rtx-4090: 3", []GPUAllocation{{"rtx-4090", 3}}},
		{"a:1", []GPUAllocation{{"a", 1}}},
	}
	for _, tc := range valid {
		got, err := ParseGPUAllocations(tc.spec)
		if err != nil {
			t.Errorf("ParseGPUAllocations(%q) error: %v", tc.spec, err)
			continue
		}
		if len(got) != len(tc.want) {
			t.Errorf("ParseGPUAllocations(%q) = %+v, want %+v", tc.spec, got, tc.want)
			continue
		}
		for i := range got {
			if got[i] != tc.want[i] {
				t.Errorf("ParseGPUAllocations(%q)[%d] = %+v, want %+v", tc.spec, i, got[i], tc.want[i])
			}
		}
	}

	invalid := []string{"", "   ", "rtx-4090,", ",rtx-4090", "rtx-4090,,rtx-3090", "rtx-3090:0", "rtx-3090:-1", "rtx-3090:abc", ":2", "rtx-3090:", "rtx-3090:2:3"}
	for _, spec := range invalid {
		got, err := ParseGPUAllocations(spec)
		if err == nil {
			t.Errorf("ParseGPUAllocations(%q) = %+v, want error", spec, got)
		}
	}
}

func TestParseIDList(t *testing.T) {
	t.Parallel()
	valid := []struct {
		spec string
		want []string
	}{
		{"", nil},
		{"   ", nil},
		{"a", []string{"a"}},
		{"a, b ,c", []string{"a", "b", "c"}},
	}
	for _, tc := range valid {
		got, err := ParseIDList(tc.spec)
		if err != nil {
			t.Errorf("ParseIDList(%q) error: %v", tc.spec, err)
			continue
		}
		if len(got) != len(tc.want) {
			t.Errorf("ParseIDList(%q) = %v, want %v", tc.spec, got, tc.want)
			continue
		}
		for i := range got {
			if got[i] != tc.want[i] {
				t.Errorf("ParseIDList(%q)[%d] = %q, want %q", tc.spec, i, got[i], tc.want[i])
			}
		}
	}
	for _, spec := range []string{",", "a,", ",a", "a,,b"} {
		if got, err := ParseIDList(spec); err == nil {
			t.Errorf("ParseIDList(%q) = %v, want error", spec, got)
		}
	}
}
