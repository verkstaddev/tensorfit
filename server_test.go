package tensorfit

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
	"testing"
)

func serve(t *testing.T, h http.Handler, method, path, body string) *httptest.ResponseRecorder {
	t.Helper()
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	return rec
}

func TestPlanEndpointDefaults(t *testing.T) {
	t.Parallel()
	cat := DefaultCatalog()
	h := NewHandler(cat)
	body := `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192}`
	rec := serve(t, h, http.MethodPost, "/v1/plan", body)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	if ct := rec.Header().Get("Content-Type"); ct != "application/json; charset=utf-8" {
		t.Errorf("Content-Type = %q", ct)
	}
	if cc := rec.Header().Get("Cache-Control"); cc != "no-store" {
		t.Errorf("Cache-Control = %q", cc)
	}
	if !strings.HasSuffix(rec.Body.String(), "\n") {
		t.Error("response body should end with a newline")
	}

	var got PlanResult
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	want, err := Plan(cat, PlanInput{
		ModelID: "llama-3.1-8b", GPUs: []GPUAllocation{{ID: "rtx-4090", Count: 1}},
		Context: 8192, Batch: 1, Quant: "all", MaxGPUs: 8, Options: DefaultOptions(),
	})
	if err != nil {
		t.Fatalf("direct Plan: %v", err)
	}
	want.Request.CandidateGPUs = append([]string(nil), want.Request.CandidateGPUs...)
	if !reflect.DeepEqual(got, *want) {
		t.Errorf("API result differs from direct Plan\n got: %+v\nwant: %+v", got, *want)
	}
	if got.Request.Quant != "all" || got.Request.MaxGPUs != 8 || len(got.Request.CandidateGPUs) != 13 {
		t.Errorf("default request summary = %+v", got.Request)
	}
	if len(got.Results) != 4 || got.CheapestFit == nil || got.CheapestFit.Quant != "q4" {
		t.Errorf("unexpected results: %d rows, cheapest %+v", len(got.Results), got.CheapestFit)
	}
}

func TestPlanEndpointOverrides(t *testing.T) {
	t.Parallel()
	cat := DefaultCatalog()
	h := NewHandler(cat)
	body := `{
	  "model": "llama-3.1-8b",
	  "gpus": [{"id": "rtx-4090", "count": 2}],
	  "context": 16384,
	  "batch": 2,
	  "quant": "q4",
	  "candidates": ["rtx-3060", "rtx-3090", "rtx-3060"],
	  "max_gpus": 2,
	  "options": {
	    "reserve_percent": 0,
	    "framework_overhead_mib": 0,
	    "prefill_chunk": 128,
	    "activation_elements_per_hidden": 8,
	    "tp_efficiency": 0.8
	  }
	}`
	rec := serve(t, h, http.MethodPost, "/v1/plan", body)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, body = %s", rec.Code, rec.Body.String())
	}
	var got PlanResult
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	wantOptions := Options{
		ReservePercent: 0, FrameworkOverheadMiB: 0, PrefillChunk: 128,
		ActivationElementsPerHidden: 8, TPEfficiency: 0.8,
	}
	want, err := Plan(cat, PlanInput{
		ModelID: "llama-3.1-8b", GPUs: []GPUAllocation{{ID: "rtx-4090", Count: 2}},
		Context: 16384, Batch: 2, Quant: "q4", Candidates: []string{"rtx-3060", "rtx-3090"},
		MaxGPUs: 2, Options: wantOptions,
	})
	if err != nil {
		t.Fatalf("direct Plan: %v", err)
	}
	if !reflect.DeepEqual(got, *want) {
		t.Errorf("override result differs from direct Plan\n got: %+v\nwant: %+v", got, *want)
	}
	if got.Request.Batch != 2 || got.Request.Quant != "q4" || got.Request.MaxGPUs != 2 || got.Request.Options != wantOptions {
		t.Errorf("request summary = %+v", got.Request)
	}
	if want := "rtx-3060,rtx-3090"; strings.Join(got.Request.CandidateGPUs, ",") != want {
		t.Errorf("candidate_gpus = %v, want %s", got.Request.CandidateGPUs, want)
	}
	if len(got.Results) != 1 || got.Results[0].Quant.ID != "q4" || got.Setup.Ranks != 2 {
		t.Errorf("filtered result = %d rows, setup ranks %d", len(got.Results), got.Setup.Ranks)
	}
	if got.Results[0].TokensPerSecPerSequence <= 0 || got.Results[0].TokensPerSec <= got.Results[0].TokensPerSecPerSequence {
		t.Errorf("batch 2 throughput should be twice the per-sequence rate: %+v", got.Results[0])
	}
}

func TestPlanEndpointErrors(t *testing.T) {
	t.Parallel()
	cat := DefaultCatalog()
	valid := `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192}`
	tooLarge := `{"model":"` + strings.Repeat("a", maxRequestBodyBytes) + `"}`
	cases := []struct {
		name       string
		handler    http.Handler
		method     string
		path       string
		body       string
		wantStatus int
		wantCode   string
		wantMsg    string
	}{
		{"GET not allowed", nil, http.MethodGet, "/v1/plan", "", http.StatusMethodNotAllowed, "method_not_allowed", "use POST /v1/plan"},
		{"PUT not allowed", nil, http.MethodPut, "/v1/plan", valid, http.StatusMethodNotAllowed, "method_not_allowed", "use POST"},
		{"unknown path", nil, http.MethodPost, "/v1/other", valid, http.StatusNotFound, "not_found", "only POST /v1/plan"},
		{"trailing slash path", nil, http.MethodPost, "/v1/plan/", valid, http.StatusNotFound, "not_found", "only POST /v1/plan"},
		{"empty body", nil, http.MethodPost, "/v1/plan", "", http.StatusBadRequest, "invalid_request", "invalid JSON"},
		{"malformed JSON", nil, http.MethodPost, "/v1/plan", `{"model":`, http.StatusBadRequest, "invalid_request", "invalid JSON"},
		{"wrong JSON type", nil, http.MethodPost, "/v1/plan", `[]`, http.StatusBadRequest, "invalid_request", "cannot unmarshal"},
		{"unknown field", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192,"bogus":1}`, http.StatusBadRequest, "invalid_request", `unknown field "bogus"`},
		{"unknown nested field", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192,"options":{"bogus":1}}`, http.StatusBadRequest, "invalid_request", `unknown field "bogus"`},
		{"trailing JSON", nil, http.MethodPost, "/v1/plan", valid + ` {"x":1}`, http.StatusBadRequest, "invalid_request", "invalid trailing data"},
		{"second empty object", nil, http.MethodPost, "/v1/plan", valid + ` {}`, http.StatusBadRequest, "invalid_request", "one JSON object"},
		{"body too large", nil, http.MethodPost, "/v1/plan", tooLarge, http.StatusRequestEntityTooLarge, "payload_too_large", "larger than 1 MiB"},
		{"missing model", nil, http.MethodPost, "/v1/plan", `{"gpus":[{"id":"rtx-4090"}],"context":8192}`, http.StatusBadRequest, "invalid_request", "model is required"},
		{"missing GPUs", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","context":8192}`, http.StatusBadRequest, "invalid_request", "gpus must contain at least one GPU"},
		{"missing context", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}]}`, http.StatusBadRequest, "invalid_request", "context must be between 1 and 131072"},
		{"context too large", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":131073}`, http.StatusBadRequest, "invalid_request", "context must be between 1 and 131072"},
		{"unknown model", nil, http.MethodPost, "/v1/plan", `{"model":"nope","gpus":[{"id":"rtx-4090"}],"context":8192}`, http.StatusBadRequest, "invalid_request", `unknown model "nope"`},
		{"unknown GPU", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"nope"}],"context":8192}`, http.StatusBadRequest, "invalid_request", `unknown GPU "nope"`},
		{"zero GPU count", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090","count":-1}],"context":8192}`, http.StatusBadRequest, "invalid_request", "count must be at least 1"},
		{"explicit zero GPU count", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090","count":0}],"context":8192}`, http.StatusBadRequest, "invalid_request", "count must be at least 1"},
		{"explicit zero batch", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192,"batch":0}`, http.StatusBadRequest, "invalid_request", "batch must be between 1 and 256"},
		{"batch too high", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192,"batch":257}`, http.StatusBadRequest, "invalid_request", "batch must be between 1 and 256"},
		{"unknown quant", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192,"quant":"q8"}`, http.StatusBadRequest, "invalid_request", `unknown quant "q8"`},
		{"unknown candidate", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192,"candidates":["nope"]}`, http.StatusBadRequest, "invalid_request", `unknown GPU "nope"`},
		{"zero max GPUs", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192,"max_gpus":0}`, http.StatusBadRequest, "invalid_request", "max_gpus must be between 1 and 64"},
		{"max GPUs too high", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192,"max_gpus":65}`, http.StatusBadRequest, "invalid_request", "max_gpus must be between 1 and 64"},
		{"bad reserve option", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192,"options":{"reserve_percent":51}}`, http.StatusBadRequest, "invalid_request", "options.reserve_percent"},
		{"bad TP option", nil, http.MethodPost, "/v1/plan", `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192,"options":{"tp_efficiency":1.1}}`, http.StatusBadRequest, "invalid_request", "options.tp_efficiency"},
		{"nil catalog", NewHandler(nil), http.MethodPost, "/v1/plan", valid, http.StatusInternalServerError, "internal_error", "catalog is not configured"},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h := tc.handler
			if h == nil {
				h = NewHandler(cat)
			}
			rec := serve(t, h, tc.method, tc.path, tc.body)
			if rec.Code != tc.wantStatus {
				t.Fatalf("status = %d, want %d; body = %s", rec.Code, tc.wantStatus, rec.Body.String())
			}
			if ct := rec.Header().Get("Content-Type"); ct != "application/json; charset=utf-8" {
				t.Errorf("Content-Type = %q", ct)
			}
			if cc := rec.Header().Get("Cache-Control"); cc != "no-store" {
				t.Errorf("Cache-Control = %q", cc)
			}
			if tc.wantStatus == http.StatusMethodNotAllowed && rec.Header().Get("Allow") != http.MethodPost {
				t.Errorf("Allow = %q, want POST", rec.Header().Get("Allow"))
			}
			var env apiErrorEnvelope
			if err := json.Unmarshal(rec.Body.Bytes(), &env); err != nil {
				t.Fatalf("decode error body: %v (body %q)", err, rec.Body.String())
			}
			if env.Error.Code != tc.wantCode {
				t.Errorf("error code = %q, want %q", env.Error.Code, tc.wantCode)
			}
			if !strings.Contains(env.Error.Message, tc.wantMsg) {
				t.Errorf("error message = %q, want substring %q", env.Error.Message, tc.wantMsg)
			}
		})
	}
}

// TestPlanHandlerConcurrentRequests checks that one shared catalog safely
// serves many requests at once under the race detector.
func TestPlanHandlerConcurrentRequests(t *testing.T) {
	cat := DefaultCatalog()
	h := NewHandler(cat)
	body := `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090"}],"context":8192,"quant":"q4"}`
	errs := make(chan string, 64)
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 8; j++ {
				rec := serve(t, h, http.MethodPost, "/v1/plan", body)
				if rec.Code != http.StatusOK {
					errs <- rec.Body.String()
					return
				}
				var res PlanResult
				if err := json.Unmarshal(rec.Body.Bytes(), &res); err != nil {
					errs <- err.Error()
					return
				}
				if len(res.Results) != 1 || res.Results[0].Memory.WeightsBytes != 4_266_076_288 {
					errs <- "unexpected plan result"
					return
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for msg := range errs {
		t.Errorf("concurrent request failed: %s", msg)
	}
}
