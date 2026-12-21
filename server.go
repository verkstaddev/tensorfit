package tensorfit

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
)

const maxRequestBodyBytes = 1 << 20

// GPURequest is one entry in the API "gpus" list. Count defaults to 1 when omitted.
type GPURequest struct {
	ID    string `json:"id"`
	Count *int   `json:"count,omitempty"`
}

// PlanOptionsRequest overrides any subset of the default planning options.
type PlanOptionsRequest struct {
	ReservePercent              *float64 `json:"reserve_percent,omitempty"`
	FrameworkOverheadMiB        *int64   `json:"framework_overhead_mib,omitempty"`
	PrefillChunk                *int     `json:"prefill_chunk,omitempty"`
	ActivationElementsPerHidden *float64 `json:"activation_elements_per_hidden,omitempty"`
	TPEfficiency                *float64 `json:"tp_efficiency,omitempty"`
}

// PlanRequest is the JSON body accepted by POST /v1/plan.
// Context is required. Batch defaults to 1, quant to "all", and max_gpus to 8.
type PlanRequest struct {
	Model      string              `json:"model"`
	GPUs       []GPURequest        `json:"gpus"`
	Context    int                 `json:"context"`
	Batch      *int                `json:"batch,omitempty"`
	Quant      string              `json:"quant,omitempty"`
	Candidates []string            `json:"candidates,omitempty"`
	MaxGPUs    *int                `json:"max_gpus,omitempty"`
	Options    *PlanOptionsRequest `json:"options,omitempty"`
}

func (r PlanRequest) input() PlanInput {
	in := PlanInput{
		ModelID:    r.Model,
		Context:    r.Context,
		Batch:      DefaultBatch,
		Quant:      r.Quant,
		Candidates: append([]string(nil), r.Candidates...),
		MaxGPUs:    DefaultMaxGPUs,
		Options:    DefaultOptions(),
	}
	if r.Batch != nil {
		in.Batch = *r.Batch
	}
	if r.MaxGPUs != nil {
		in.MaxGPUs = *r.MaxGPUs
	}
	for _, g := range r.GPUs {
		count := 1
		if g.Count != nil {
			count = *g.Count
		}
		in.GPUs = append(in.GPUs, GPUAllocation{ID: g.ID, Count: count})
	}
	if r.Options != nil {
		o := &in.Options
		if r.Options.ReservePercent != nil {
			o.ReservePercent = *r.Options.ReservePercent
		}
		if r.Options.FrameworkOverheadMiB != nil {
			o.FrameworkOverheadMiB = *r.Options.FrameworkOverheadMiB
		}
		if r.Options.PrefillChunk != nil {
			o.PrefillChunk = *r.Options.PrefillChunk
		}
		if r.Options.ActivationElementsPerHidden != nil {
			o.ActivationElementsPerHidden = *r.Options.ActivationElementsPerHidden
		}
		if r.Options.TPEfficiency != nil {
			o.TPEfficiency = *r.Options.TPEfficiency
		}
	}
	return in
}

type apiErrorBody struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type apiErrorEnvelope struct {
	Error apiErrorBody `json:"error"`
}

// NewHandler returns the HTTP handler for the single planning endpoint.
func NewHandler(cat *Catalog) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/plan" {
			writeAPIError(w, http.StatusNotFound, "not_found", "only POST /v1/plan is available")
			return
		}
		if r.Method != http.MethodPost {
			writeAPIError(w, http.StatusMethodNotAllowed, "method_not_allowed", "use POST /v1/plan")
			return
		}
		if cat == nil {
			writeAPIError(w, http.StatusInternalServerError, "internal_error", "catalog is not configured")
			return
		}
		handlePlan(w, r, cat)
	})
}

func handlePlan(w http.ResponseWriter, r *http.Request, cat *Catalog) {
	body := http.MaxBytesReader(w, r.Body, maxRequestBodyBytes)
	dec := json.NewDecoder(body)
	dec.DisallowUnknownFields()

	var req PlanRequest
	if err := dec.Decode(&req); err != nil {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			writeAPIError(w, http.StatusRequestEntityTooLarge, "payload_too_large", "request body is larger than 1 MiB")
			return
		}
		writeAPIError(w, http.StatusBadRequest, "invalid_request", "invalid JSON: "+err.Error())
		return
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			writeAPIError(w, http.StatusRequestEntityTooLarge, "payload_too_large", "request body is larger than 1 MiB")
			return
		}
		if err == nil {
			writeAPIError(w, http.StatusBadRequest, "invalid_request", "request body must contain one JSON object")
			return
		}
		writeAPIError(w, http.StatusBadRequest, "invalid_request", "invalid trailing data: "+err.Error())
		return
	}

	res, err := Plan(cat, req.input())
	if err != nil {
		writeAPIError(w, http.StatusBadRequest, "invalid_request", err.Error())
		return
	}
	data, err := json.Marshal(res)
	if err != nil {
		writeAPIError(w, http.StatusInternalServerError, "internal_error", "could not encode the plan")
		return
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(http.StatusOK)
	_, _ = fmt.Fprintf(w, "%s\n", data)
}

func writeAPIError(w http.ResponseWriter, status int, code, message string) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	if status == http.StatusMethodNotAllowed {
		w.Header().Set("Allow", http.MethodPost)
	}
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(apiErrorEnvelope{Error: apiErrorBody{Code: code, Message: message}})
}
