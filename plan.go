package tensorfit

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

// GPUAllocation asks for Count identical GPUs of one catalog type.
type GPUAllocation struct {
	ID    string `json:"id"`
	Count int    `json:"count"`
}

// PlanInput is the full request for a plan.
type PlanInput struct {
	ModelID    string
	GPUs       []GPUAllocation
	Context    int
	Batch      int
	Quant      string // "all" or a quant id; empty means "all"
	Candidates []string
	MaxGPUs    int
	Options    Options
}

// RequestSummary records the normalized inputs that produced a result.
type RequestSummary struct {
	Context       int      `json:"context"`
	Batch         int      `json:"batch"`
	Quant         string   `json:"quant"`
	CandidateGPUs []string `json:"candidate_gpus"`
	MaxGPUs       int      `json:"max_gpus"`
	Options       Options  `json:"options"`
}

// RankGPU is one accelerator in the requested setup.
type RankGPU struct {
	Rank               int     `json:"rank"`
	ID                 string  `json:"id"`
	Name               string  `json:"name"`
	VRAMBytes          int64   `json:"vram_bytes"`
	MemoryBandwidthGBs float64 `json:"memory_bandwidth_gbs"`
	ComputeClass       string  `json:"compute_class"`
	PriceUSD           float64 `json:"price_usd"`
}

// Setup describes the hardware that was evaluated.
type Setup struct {
	Ranks         int       `json:"ranks"`
	GPUs          []RankGPU `json:"gpus"`
	CapacityBytes int64     `json:"capacity_bytes"`
	TotalPriceUSD float64   `json:"total_price_usd"`
}

// QuantInfo is the resolved format used for one row of the result.
type QuantInfo struct {
	ID            string  `json:"id"`
	Name          string  `json:"name"`
	Bits          int     `json:"bits"`
	GroupSize     int     `json:"group_size"`
	ScaleBytes    int     `json:"scale_bytes"`
	ZeroBytes     int     `json:"zero_bytes"`
	EffectiveBits float64 `json:"effective_bits"`
}

// MemoryBreakdown lists every memory line for the whole setup. The total is
// used + reserve, where reserve is capacity held back from the GPUs.
type MemoryBreakdown struct {
	WeightsBytes           int64 `json:"weights_bytes"`
	WeightsPayloadBytes    int64 `json:"weights_payload_bytes"`
	WeightsOverheadBytes   int64 `json:"weights_overhead_bytes"`
	KVCacheBytes           int64 `json:"kv_cache_bytes"`
	ActivationsBytes       int64 `json:"activations_bytes"`
	FrameworkOverheadBytes int64 `json:"framework_overhead_bytes"`
	ReserveBytes           int64 `json:"reserve_bytes"`
	UsedBytes              int64 `json:"used_bytes"`
	TotalBytes             int64 `json:"total_bytes"`
	CapacityBytes          int64 `json:"capacity_bytes"`
	HeadroomBytes          int64 `json:"headroom_bytes"`
}

// RankUsage is one tensor-parallel shard. Weights and KV cache are split
// evenly. Activations and framework overhead are charged in full per rank.
type RankUsage struct {
	Rank                   int    `json:"rank"`
	GPU                    string `json:"gpu_id"`
	WeightsBytes           int64  `json:"weights_bytes"`
	KVCacheBytes           int64  `json:"kv_cache_bytes"`
	ActivationsBytes       int64  `json:"activations_bytes"`
	FrameworkOverheadBytes int64  `json:"framework_overhead_bytes"`
	ReserveBytes           int64  `json:"reserve_bytes"`
	UsedBytes              int64  `json:"used_bytes"`
	TotalBytes             int64  `json:"total_bytes"`
	CapacityBytes          int64  `json:"capacity_bytes"`
	HeadroomBytes          int64  `json:"headroom_bytes"`
	Fits                   bool   `json:"fits"`
}

// CheapestFit is one homogeneous multi-GPU set found by the cost search.
// The plan-level copy also fills Quant.
type CheapestFit struct {
	Quant          string  `json:"quant,omitempty"`
	GPU            string  `json:"gpu_id"`
	GPUName        string  `json:"gpu_name"`
	Count          int     `json:"count"`
	PricePerGPUUSD float64 `json:"price_per_gpu_usd"`
	TotalPriceUSD  float64 `json:"total_price_usd"`
	CapacityBytes  int64   `json:"capacity_bytes"`
	TokensPerSec   float64 `json:"tokens_per_sec"`
}

// QuantResult is the answer for one weight format.
type QuantResult struct {
	Quant                   QuantInfo       `json:"quant"`
	Fits                    bool            `json:"fits"`
	MaxContext              int             `json:"max_context"`
	TokensPerSec            float64         `json:"tokens_per_sec"`
	TokensPerSecPerSequence float64         `json:"tokens_per_sec_per_sequence"`
	Memory                  MemoryBreakdown `json:"memory"`
	Split                   []RankUsage     `json:"split"`
	Cheapest                *CheapestFit    `json:"cheapest"`
}

// PlanResult is the machine-readable answer printed by the CLI and API.
type PlanResult struct {
	SchemaVersion int            `json:"schema_version"`
	Model         Model          `json:"model"`
	Request       RequestSummary `json:"request"`
	Setup         Setup          `json:"setup"`
	Results       []QuantResult  `json:"results"`
	CheapestFit   *CheapestFit   `json:"cheapest_fit"`
}

// Plan evaluates each selected quantization on the requested GPUs and searches
// the candidate GPUs for the cheapest homogeneous set that fits.
func Plan(cat *Catalog, in PlanInput) (*PlanResult, error) {
	if cat == nil {
		return nil, errors.New("catalog is required")
	}
	model, ok := cat.Model(in.ModelID)
	if !ok {
		if in.ModelID == "" {
			return nil, errors.New("model is required")
		}
		return nil, fmt.Errorf("unknown model %q (available: %s)", in.ModelID, strings.Join(modelIDs(cat), ", "))
	}
	if err := ValidateOptions(in.Options); err != nil {
		return nil, err
	}
	if in.Context < 1 || in.Context > model.MaxContext {
		return nil, fmt.Errorf("context must be between 1 and %d for %s", model.MaxContext, model.ID)
	}
	if in.Batch < 1 || in.Batch > maxBatchSize {
		return nil, fmt.Errorf("batch must be between 1 and %d", maxBatchSize)
	}

	ranks, err := expandRanks(cat, in.GPUs)
	if err != nil {
		return nil, err
	}

	candidates, err := resolveCandidates(cat, in.Candidates)
	if err != nil {
		return nil, err
	}
	if in.MaxGPUs < 1 || in.MaxGPUs > maxCheapestGPUs {
		return nil, fmt.Errorf("max_gpus must be between 1 and %d", maxCheapestGPUs)
	}

	quants, err := selectQuants(cat, in.Quant)
	if err != nil {
		return nil, err
	}

	setup := buildSetup(ranks)
	summary := RequestSummary{
		Context:       in.Context,
		Batch:         in.Batch,
		Quant:         quantFilterName(in.Quant),
		CandidateGPUs: make([]string, len(candidates)),
		MaxGPUs:       in.MaxGPUs,
		Options:       in.Options,
	}
	for i, g := range candidates {
		summary.CandidateGPUs[i] = g.ID
	}

	result := &PlanResult{
		SchemaVersion: SchemaVersion,
		Model:         model,
		Request:       summary,
		Setup:         setup,
		Results:       make([]QuantResult, 0, len(quants)),
	}

	for _, q := range quants {
		eval := evaluate(model, q, ranks, in.Context, in.Batch, in.Options)
		maxCtx := maxFittingContext(model, q, ranks, in.Batch, in.Options)
		tps, perSeq := 0.0, 0.0
		if eval.Fits {
			tps, perSeq = estimateSpeed(eval.Memory.WeightsBytes, eval.Memory.KVCacheBytes, ranks, in.Batch, in.Options)
		}
		cheapest := cheapestSet(model, q, candidates, in.Context, in.Batch, in.MaxGPUs, in.Options)
		result.Results = append(result.Results, QuantResult{
			Quant: QuantInfo{
				ID:            q.ID,
				Name:          q.Name,
				Bits:          q.Bits,
				GroupSize:     q.GroupSize,
				ScaleBytes:    q.ScaleBytes,
				ZeroBytes:     q.ZeroBytes,
				EffectiveBits: q.EffectiveBits(),
			},
			Fits:                    eval.Fits,
			MaxContext:              maxCtx,
			TokensPerSec:            tps,
			TokensPerSecPerSequence: perSeq,
			Memory:                  eval.Memory,
			Split:                   eval.Split,
			Cheapest:                cheapest,
		})
	}
	result.CheapestFit = pickOverallCheapest(result.Results)
	return result, nil
}

func modelIDs(c *Catalog) []string {
	models := c.Models()
	ids := make([]string, len(models))
	for i, m := range models {
		ids[i] = m.ID
	}
	return ids
}

func gpuIDs(c *Catalog) []string {
	gpus := c.GPUs()
	ids := make([]string, len(gpus))
	for i, g := range gpus {
		ids[i] = g.ID
	}
	return ids
}

func quantIDs(c *Catalog) []string {
	quants := c.Quants()
	ids := make([]string, len(quants))
	for i, q := range quants {
		ids[i] = q.ID
	}
	return ids
}

func expandRanks(cat *Catalog, allocs []GPUAllocation) ([]GPU, error) {
	if len(allocs) == 0 {
		return nil, errors.New("gpus must contain at least one GPU")
	}
	var ranks []GPU
	for i, a := range allocs {
		g, ok := cat.GPU(a.ID)
		if !ok {
			if a.ID == "" {
				return nil, fmt.Errorf("gpus[%d].id is required", i)
			}
			return nil, fmt.Errorf("gpus[%d]: unknown GPU %q (available: %s)", i, a.ID, strings.Join(gpuIDs(cat), ", "))
		}
		if a.Count < 1 {
			return nil, fmt.Errorf("gpus[%d] (%s): count must be at least 1", i, a.ID)
		}
		if a.Count > maxRanks || len(ranks) > maxRanks-a.Count {
			return nil, fmt.Errorf("setup has more than %d ranks", maxRanks)
		}
		for j := 0; j < a.Count; j++ {
			ranks = append(ranks, g)
		}
	}
	return ranks, nil
}

func resolveCandidates(cat *Catalog, ids []string) ([]GPU, error) {
	if len(ids) == 0 {
		return cat.GPUs(), nil
	}
	seen := make(map[string]bool, len(ids))
	out := make([]GPU, 0, len(ids))
	for i, id := range ids {
		g, ok := cat.GPU(id)
		if !ok {
			if id == "" {
				return nil, fmt.Errorf("candidates[%d] is empty", i)
			}
			return nil, fmt.Errorf("candidates[%d]: unknown GPU %q (available: %s)", i, id, strings.Join(gpuIDs(cat), ", "))
		}
		if seen[id] {
			continue
		}
		seen[id] = true
		out = append(out, g)
	}
	return out, nil
}

func quantFilterName(filter string) string {
	if filter == "" {
		return "all"
	}
	return filter
}

func selectQuants(cat *Catalog, filter string) ([]Quant, error) {
	if filter == "" || filter == "all" {
		return cat.Quants(), nil
	}
	q, ok := cat.Quant(filter)
	if !ok {
		return nil, fmt.Errorf("unknown quant %q (available: all, %s)", filter, strings.Join(quantIDs(cat), ", "))
	}
	return []Quant{q}, nil
}

func buildSetup(ranks []GPU) Setup {
	s := Setup{
		Ranks: len(ranks),
		GPUs:  make([]RankGPU, len(ranks)),
	}
	for i, g := range ranks {
		vram := vramBytes(g)
		s.GPUs[i] = RankGPU{
			Rank:               i,
			ID:                 g.ID,
			Name:               g.Name,
			VRAMBytes:          vram,
			MemoryBandwidthGBs: g.MemoryBandwidthGBs,
			ComputeClass:       g.ComputeClass,
			PriceUSD:           g.PriceUSD,
		}
		s.CapacityBytes += vram
		s.TotalPriceUSD += g.PriceUSD
	}
	return s
}

type quantEvaluation struct {
	Fits   bool
	Memory MemoryBreakdown
	Split  []RankUsage
}

func evaluate(m Model, q Quant, ranks []GPU, context, batch int, o Options) quantEvaluation {
	n := len(ranks)
	weights := weightsFor(m.Parameters, q)
	kv := kvCacheBytes(m, context, batch)
	actPerRank := activationBytes(m, context, batch, o)
	overheadPerRank := o.FrameworkOverheadMiB * bytesPerMiB

	mem := MemoryBreakdown{
		WeightsBytes:           weights.TotalBytes,
		WeightsPayloadBytes:    weights.PayloadBytes,
		WeightsOverheadBytes:   weights.OverheadBytes,
		KVCacheBytes:           kv,
		ActivationsBytes:       actPerRank * int64(n),
		FrameworkOverheadBytes: overheadPerRank * int64(n),
	}
	split := make([]RankUsage, n)
	allFit := true
	for i, g := range ranks {
		capBytes := vramBytes(g)
		reserve := reserveBytes(capBytes, o.ReservePercent)
		used := splitEven(weights.TotalBytes, i, n) + splitEven(kv, i, n) + actPerRank + overheadPerRank
		total := used + reserve
		headroom := capBytes - total
		fits := total <= capBytes
		if !fits {
			allFit = false
		}
		split[i] = RankUsage{
			Rank:                   i,
			GPU:                    g.ID,
			WeightsBytes:           splitEven(weights.TotalBytes, i, n),
			KVCacheBytes:           splitEven(kv, i, n),
			ActivationsBytes:       actPerRank,
			FrameworkOverheadBytes: overheadPerRank,
			ReserveBytes:           reserve,
			UsedBytes:              used,
			TotalBytes:             total,
			CapacityBytes:          capBytes,
			HeadroomBytes:          headroom,
			Fits:                   fits,
		}
		mem.ReserveBytes += reserve
		mem.UsedBytes += used
		mem.TotalBytes += total
		mem.CapacityBytes += capBytes
	}
	mem.HeadroomBytes = mem.CapacityBytes - mem.TotalBytes
	return quantEvaluation{Fits: allFit, Memory: mem, Split: split}
}

func maxFittingContext(m Model, q Quant, ranks []GPU, batch int, o Options) int {
	if !productFitsAtContext(m, q, ranks, 1, batch, o) {
		return 0
	}
	lo, hi := 1, m.MaxContext
	for lo < hi {
		mid := lo + (hi-lo+1)/2
		if productFitsAtContext(m, q, ranks, mid, batch, o) {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	return lo
}

// estimateSpeed returns aggregate tokens/s across the batch and tokens/s for
// one sequence. A decode step reads weights once and the KV cache for every
// sequence. Tensor parallel adds a fixed efficiency loss per extra rank.
func estimateSpeed(weightsBytes, kvBytes int64, ranks []GPU, batch int, o Options) (total, perSequence float64) {
	n := len(ranks)
	eff := math.Pow(o.TPEfficiency, float64(n-1))
	slowest := 0.0
	for i, g := range ranks {
		rankBytes := splitEven(weightsBytes, i, n) + splitEven(kvBytes, i, n)
		bandwidth := g.MemoryBandwidthGBs * 1e9 * eff
		step := float64(rankBytes) / bandwidth
		if step > slowest {
			slowest = step
		}
	}
	if slowest <= 0 {
		return 0, 0
	}
	perSequence = 1 / slowest
	return perSequence * float64(batch), perSequence
}

func cheapestSet(m Model, q Quant, candidates []GPU, context, batch, maxGPUs int, o Options) *CheapestFit {
	var best *CheapestFit
	for _, g := range candidates {
		for count := 1; count <= maxGPUs; count++ {
			ranks := make([]GPU, count)
			for i := range ranks {
				ranks[i] = g
			}
			eval := evaluate(m, q, ranks, context, batch, o)
			if !eval.Fits {
				continue
			}
			tps, _ := estimateSpeed(eval.Memory.WeightsBytes, eval.Memory.KVCacheBytes, ranks, batch, o)
			cand := CheapestFit{
				GPU:            g.ID,
				GPUName:        g.Name,
				Count:          count,
				PricePerGPUUSD: g.PriceUSD,
				TotalPriceUSD:  g.PriceUSD * float64(count),
				CapacityBytes:  eval.Memory.CapacityBytes,
				TokensPerSec:   tps,
			}
			if best == nil || cheaperSet(cand, *best) {
				c := cand
				best = &c
			}
		}
	}
	return best
}

const priceEpsilon = 1e-9

// cheaperSet orders sets by total price, then speed, then GPU count, then id.
func cheaperSet(a, b CheapestFit) bool {
	if math.Abs(a.TotalPriceUSD-b.TotalPriceUSD) > priceEpsilon {
		return a.TotalPriceUSD < b.TotalPriceUSD
	}
	if math.Abs(a.TokensPerSec-b.TokensPerSec) > 1e-12 {
		return a.TokensPerSec > b.TokensPerSec
	}
	if a.Count != b.Count {
		return a.Count < b.Count
	}
	return a.GPU < b.GPU
}

// pickOverallCheapest chooses the lowest-cost per-quant set. Ties prefer
// higher tokens/s, fewer GPUs, then the earlier quant in catalog order.
func pickOverallCheapest(results []QuantResult) *CheapestFit {
	var best *CheapestFit
	for _, r := range results {
		if r.Cheapest == nil {
			continue
		}
		cand := *r.Cheapest
		cand.Quant = r.Quant.ID
		if best == nil || overallCheaper(cand, *best) {
			c := cand
			best = &c
		}
	}
	return best
}

func overallCheaper(a, b CheapestFit) bool {
	if math.Abs(a.TotalPriceUSD-b.TotalPriceUSD) > priceEpsilon {
		return a.TotalPriceUSD < b.TotalPriceUSD
	}
	if math.Abs(a.TokensPerSec-b.TokensPerSec) > 1e-12 {
		return a.TokensPerSec > b.TokensPerSec
	}
	return a.Count < b.Count
}
