package tensorfit

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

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
		{"huge GPU count", cat, func(in *PlanInput) {
			in.GPUs = []GPUAllocation{{ID: "small", Count: 2}, {ID: "small", Count: 9223372036854775807}}
		}, "more than 256 ranks"},
		{"overflowing rank sum", cat, func(in *PlanInput) {
			in.GPUs = []GPUAllocation{{ID: "small", Count: 200}, {ID: "small", Count: 100}}
		}, "more than 256 ranks"},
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
