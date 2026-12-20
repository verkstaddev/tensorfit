package tensorfit

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"text/tabwriter"
)

const (
	quantCol  = 4
	fitsCol   = 6
	numberCol = 10
)

// FormatPlan renders a plan as a human-readable text report.
func FormatPlan(res *PlanResult) string {
	var b strings.Builder
	w := tabwriter.NewWriter(&b, 0, 4, 2, ' ', 0)

	fmt.Fprintln(w, "Tensorfit plan")
	fmt.Fprintf(w, "Model: %s (%s)\n", res.Model.Name, res.Model.ID)
	fmt.Fprintf(w, "Request: context %s, batch %d, quant %s\n", commaInt(int64(res.Request.Context)), res.Request.Batch, res.Request.Quant)
	fmt.Fprintf(w, "Setup: %s (%s total, %s)\n", describeSetup(res.Setup.GPUs), formatGiB(res.Setup.CapacityBytes), rankPhrase(res.Setup.Ranks))
	o := res.Request.Options
	fmt.Fprintf(w, "Assumptions: %.1f%% reserve, %.2f GiB overhead per GPU, %d-token prefill chunk, %g activation elements per hidden element, %.2f TP efficiency\n",
		o.ReservePercent, float64(o.FrameworkOverheadMiB)/1024, o.PrefillChunk, o.ActivationElementsPerHidden, o.TPEfficiency)
	fmt.Fprintln(w)

	fmt.Fprintf(w, "Quant\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\n",
		fitsCol, "Fits", numberCol-1, "Max ctx", numberCol, "Weights", numberCol, "KV cache", numberCol, "Activ.",
		numberCol, "Overhead", numberCol, "Reserve", numberCol, "Total", numberCol, "Headroom", numberCol, "Est. tok/s")
	for _, r := range res.Results {
		maxCtx := "none"
		if r.MaxContext > 0 {
			maxCtx = commaInt(int64(r.MaxContext))
		}
		rate := "n/a"
		if r.Fits {
			rate = formatRate(r.TokensPerSec)
		}
		fmt.Fprintf(w, "%s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\n",
			r.Quant.ID, fitsCol, yesNo(r.Fits), numberCol-1, maxCtx,
			numberCol, formatGiB(r.Memory.WeightsBytes),
			numberCol, formatGiB(r.Memory.KVCacheBytes),
			numberCol, formatGiB(r.Memory.ActivationsBytes),
			numberCol, formatGiB(r.Memory.FrameworkOverheadBytes),
			numberCol, formatGiB(r.Memory.ReserveBytes),
			numberCol, formatGiB(r.Memory.TotalBytes),
			numberCol, formatGiB(r.Memory.HeadroomBytes),
			numberCol, rate)
	}
	fmt.Fprintln(w)

	fmt.Fprintf(w, "Cheapest sets at context %s, batch %d (up to %s; %s)\n",
		commaInt(int64(res.Request.Context)), res.Request.Batch, gpuCount(res.Request.MaxGPUs), candidateTypes(len(res.Request.CandidateGPUs)))
	fmt.Fprintf(w, "Quant\tGPU set\tPrice\tEst. tok/s\n")
	for _, r := range res.Results {
		if r.Cheapest == nil {
			fmt.Fprintf(w, "%s\tnone\t-\t-\n", r.Quant.ID)
			continue
		}
		c := r.Cheapest
		fmt.Fprintf(w, "%s\t%dx %s\t%s\t%s\n", r.Quant.ID, c.Count, c.GPUName, formatUSD(c.TotalPriceUSD), formatRate(c.TokensPerSec))
	}
	fmt.Fprintln(w)
	if res.CheapestFit == nil {
		fmt.Fprintf(w, "Cheapest overall: none found within %s\n", gpuCount(res.Request.MaxGPUs))
	} else {
		c := res.CheapestFit
		fmt.Fprintf(w, "Cheapest overall: %s on %dx %s, %s, est. %s tok/s\n", c.Quant, c.Count, c.GPUName, formatUSD(c.TotalPriceUSD), formatRate(c.TokensPerSec))
	}

	if res.Setup.Ranks > 1 {
		fmt.Fprintln(w)
		fmt.Fprintln(w, "Tensor parallel split (weights and KV cache split evenly; activations and overhead charged per rank)")
		fmt.Fprintf(w, "Quant\t%*s\tGPU\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\n",
			quantCol, "Rank", numberCol, "Weights", numberCol, "KV cache", numberCol, "Activ.", numberCol, "Overhead",
			numberCol, "Reserve", numberCol, "Total", numberCol, "Capacity", numberCol, "Headroom", fitsCol, "Fits")
		for _, r := range res.Results {
			for i, s := range r.Split {
				name := s.GPU
				if i < len(res.Setup.GPUs) && res.Setup.GPUs[i].Rank == s.Rank {
					name = res.Setup.GPUs[i].Name
				}
				fmt.Fprintf(w, "%s\t%*d\t%s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\t%*s\n",
					r.Quant.ID, quantCol, s.Rank, name,
					numberCol, formatGiB(s.WeightsBytes),
					numberCol, formatGiB(s.KVCacheBytes),
					numberCol, formatGiB(s.ActivationsBytes),
					numberCol, formatGiB(s.FrameworkOverheadBytes),
					numberCol, formatGiB(s.ReserveBytes),
					numberCol, formatGiB(s.TotalBytes),
					numberCol, formatGiB(s.CapacityBytes),
					numberCol, formatGiB(s.HeadroomBytes),
					fitsCol, yesNo(s.Fits))
			}
		}
	}
	if err := w.Flush(); err != nil {
		return b.String()
	}
	return b.String()
}

func yesNo(v bool) string {
	if v {
		return "yes"
	}
	return "no"
}

func gpuCount(n int) string {
	if n == 1 {
		return "1 GPU"
	}
	return fmt.Sprintf("%d GPUs", n)
}

func candidateTypes(n int) string {
	if n == 1 {
		return "1 candidate GPU type"
	}
	return fmt.Sprintf("%d candidate GPU types", n)
}

func rankPhrase(n int) string {
	if n == 1 {
		return "1 tensor-parallel rank"
	}
	return fmt.Sprintf("%d tensor-parallel ranks", n)
}

func describeSetup(gpus []RankGPU) string {
	type entry struct {
		name  string
		count int
	}
	var entries []entry
	index := make(map[string]int)
	for _, g := range gpus {
		if i, ok := index[g.ID]; ok {
			entries[i].count++
			continue
		}
		index[g.ID] = len(entries)
		entries = append(entries, entry{name: g.Name, count: 1})
	}
	parts := make([]string, len(entries))
	for i, e := range entries {
		parts[i] = fmt.Sprintf("%dx %s", e.count, e.name)
	}
	return strings.Join(parts, " + ")
}

func commaInt(v int64) string {
	neg := v < 0
	if neg {
		v = -v
	}
	s := strconv.FormatInt(v, 10)
	if len(s) <= 3 {
		if neg {
			return "-" + s
		}
		return s
	}
	var b strings.Builder
	if neg {
		b.WriteByte('-')
	}
	first := len(s) % 3
	if first == 0 {
		first = 3
	}
	b.WriteString(s[:first])
	for i := first; i < len(s); i += 3 {
		b.WriteByte(',')
		b.WriteString(s[i : i+3])
	}
	return b.String()
}

func addThousands(s string) string {
	parts := strings.SplitN(s, ".", 2)
	intPart := parts[0]
	sign := ""
	if strings.HasPrefix(intPart, "-") {
		sign = "-"
		intPart = intPart[1:]
	}
	var b strings.Builder
	b.WriteString(sign)
	first := len(intPart) % 3
	if first == 0 {
		first = 3
	}
	b.WriteString(intPart[:first])
	for i := first; i < len(intPart); i += 3 {
		b.WriteByte(',')
		b.WriteString(intPart[i : i+3])
	}
	if len(parts) == 2 {
		b.WriteByte('.')
		b.WriteString(parts[1])
	}
	return b.String()
}

func formatGiB(bytes int64) string {
	return fmt.Sprintf("%.2f GiB", float64(bytes)/float64(1<<30))
}

func formatRate(v float64) string {
	return addThousands(fmt.Sprintf("%.1f", v))
}

func formatUSD(v float64) string {
	if math.Abs(v-math.Round(v)) < 1e-9 {
		return "$" + commaInt(int64(math.Round(v)))
	}
	return "$" + addThousands(fmt.Sprintf("%.2f", v))
}
