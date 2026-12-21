package tensorfit

import (
	"fmt"
	"math"
)

const (
	bytesPerMiB          = int64(1 << 20)
	kvElementBytes       = 2 // FP16 KV cache
	activationElemBytes  = 2 // FP16 activations
	maxBatchSize         = 256
	maxRanks             = 256
	maxCheapestGPUs      = 64
	maxPrefillChunk      = 1_048_576
	maxOverheadMiB       = int64(65_536)
	maxReservePercent    = 50.0
	maxActivationFactor  = 128.0
	minActivationFactor  = 1.0
	minTPEfficiency      = 0.1
	defaultReserve       = 5.0
	defaultOverheadMiB   = int64(512)
	defaultPrefillChunk  = 512
	defaultActivationFac = 12.0
	defaultTPEfficiency  = 0.9
)

// Options are the serving assumptions that are not part of the model or GPU.
type Options struct {
	ReservePercent              float64 `json:"reserve_percent"`
	FrameworkOverheadMiB        int64   `json:"framework_overhead_mib"`
	PrefillChunk                int     `json:"prefill_chunk"`
	ActivationElementsPerHidden float64 `json:"activation_elements_per_hidden"`
	TPEfficiency                float64 `json:"tp_efficiency"`
}

// DefaultMaxGPUs is the largest homogeneous GPU set the cheapest-fit search
// tries when no other limit is given. DefaultBatch is the default number of
// concurrent sequences.
const (
	DefaultMaxGPUs = 8
	DefaultBatch   = 1
)

// MaxRanks, MaxBatchSize and MaxCheapestGPUs are the upper limits accepted by Plan.
const (
	MaxRanks        = maxRanks
	MaxBatchSize    = maxBatchSize
	MaxCheapestGPUs = maxCheapestGPUs
)

// DefaultOptions returns the assumptions used when no overrides are given.
// They are documented in docs/formulas.md.
func DefaultOptions() Options {
	return Options{
		ReservePercent:              defaultReserve,
		FrameworkOverheadMiB:        defaultOverheadMiB,
		PrefillChunk:                defaultPrefillChunk,
		ActivationElementsPerHidden: defaultActivationFac,
		TPEfficiency:                defaultTPEfficiency,
	}
}

// ValidateOptions checks ranges and rejects non-finite numbers.
func ValidateOptions(o Options) error {
	if math.IsNaN(o.ReservePercent) || math.IsInf(o.ReservePercent, 0) || o.ReservePercent < 0 || o.ReservePercent > maxReservePercent {
		return fmt.Errorf("options.reserve_percent must be between 0 and %.0f", maxReservePercent)
	}
	if o.FrameworkOverheadMiB < 0 || o.FrameworkOverheadMiB > maxOverheadMiB {
		return fmt.Errorf("options.framework_overhead_mib must be between 0 and %d", maxOverheadMiB)
	}
	if o.PrefillChunk < 1 || o.PrefillChunk > maxPrefillChunk {
		return fmt.Errorf("options.prefill_chunk must be between 1 and %d", maxPrefillChunk)
	}
	if math.IsNaN(o.ActivationElementsPerHidden) || math.IsInf(o.ActivationElementsPerHidden, 0) ||
		o.ActivationElementsPerHidden < minActivationFactor || o.ActivationElementsPerHidden > maxActivationFactor {
		return fmt.Errorf("options.activation_elements_per_hidden must be between %.0f and %.0f", minActivationFactor, maxActivationFactor)
	}
	if math.IsNaN(o.TPEfficiency) || math.IsInf(o.TPEfficiency, 0) || o.TPEfficiency < minTPEfficiency || o.TPEfficiency > 1 {
		return fmt.Errorf("options.tp_efficiency must be between %.1f and 1", minTPEfficiency)
	}
	return nil
}

type weightMemory struct {
	PayloadBytes  int64
	OverheadBytes int64
	TotalBytes    int64
}

// weightsFor computes packed weight bytes and per-group quantization metadata.
// Payload bytes are rounded up to a whole byte. Each group, including a
// partial last group, stores ScaleBytes+ZeroBytes of metadata.
func weightsFor(parameters int64, q Quant) weightMemory {
	payload := ceilDiv(parameters*int64(q.Bits), 8)
	var overhead int64
	if q.GroupSize > 0 {
		groups := ceilDiv(parameters, int64(q.GroupSize))
		overhead = groups * int64(q.ScaleBytes+q.ZeroBytes)
	}
	return weightMemory{
		PayloadBytes:  payload,
		OverheadBytes: overhead,
		TotalBytes:    payload + overhead,
	}
}

// kvCacheBytes returns the FP16 KV cache for every layer, sequence and token.
// Full-attention layers hold Context tokens. Local sliding-window layers hold
// at most SlidingWindow tokens.
func kvCacheBytes(m Model, context, batch int) int64 {
	globalLayers := int64(m.Layers - m.LocalLayers)
	layerTokens := globalLayers * int64(context)
	if m.LocalLayers > 0 {
		window := context
		if m.SlidingWindow < window {
			window = m.SlidingWindow
		}
		layerTokens += int64(m.LocalLayers) * int64(window)
	}
	bytesPerLayerToken := int64(2*kvElementBytes) * int64(m.KVHeads) * int64(m.HeadDim) * int64(batch)
	return layerTokens * bytesPerLayerToken
}

// activationBytes is the peak working set of one forward pass. Only the tokens
// in one prefill chunk (or the whole context, if shorter) are live at once.
// Decode passes are smaller, so the prefill case sets the peak.
func activationBytes(m Model, context, batch int, o Options) int64 {
	tokens := min(context, o.PrefillChunk)
	peakTokens := float64(batch) * float64(tokens)
	return int64(math.Ceil(peakTokens * float64(m.HiddenSize) * o.ActivationElementsPerHidden * activationElemBytes))
}

func reserveBytes(capacityBytes int64, percent float64) int64 {
	if percent == 0 {
		return 0
	}
	return int64(math.Ceil(float64(capacityBytes) * percent / 100))
}

func vramBytes(g GPU) int64 {
	return g.VRAMMiB * bytesPerMiB
}

func ceilDiv(a, b int64) int64 {
	return (a + b - 1) / b
}

// splitEven divides total into n integer parts. Earlier ranks take the
// remaining bytes, so the parts always add back to total.
func splitEven(total int64, rank, n int) int64 {
	base := total / int64(n)
	rem := total % int64(n)
	if int64(rank) < rem {
		return base + 1
	}
	return base
}

// productFitsAtContext reports whether every rank fits. It delegates to
// evaluate so the fit rule is defined in one place.
func productFitsAtContext(m Model, q Quant, ranks []GPU, context, batch int, o Options) bool {
	return evaluate(m, q, ranks, context, batch, o).Fits
}
