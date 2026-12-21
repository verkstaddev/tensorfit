package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	tensorfit "github.com/verkstaddev/tensorfit"
)

const usageText = `Tensorfit plans quantized LLM memory and decode speed on GPU setups.

Usage:
  tensorfit plan -model <id> -gpus <list> -context <tokens> [flags]
  tensorfit serve [-addr <host:port>] [flags]

Run "tensorfit plan -h" or "tensorfit serve -h" for flags.
`

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) == 0 {
		fmt.Fprint(stderr, usageText)
		return 2
	}
	switch args[0] {
	case "plan":
		return runPlan(args[1:], stdout, stderr)
	case "serve":
		return runServe(args[1:], stdout, stderr)
	case "help", "-h", "--help":
		fmt.Fprint(stdout, usageText)
		return 0
	default:
		fmt.Fprintf(stderr, "tensorfit: unknown command %q\n\n%s", args[0], usageText)
		return 2
	}
}

func runPlan(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("plan", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		modelID     string
		gpuSpec     string
		candidates  string
		modelsPath  string
		gpusPath    string
		quantsPath  string
		quant       string
		contextLen  int
		batch       int
		maxGPUs     int
		prefill     int
		overheadMiB int64
		reserve     float64
		actFactor   float64
		tpEff       float64
		asJSON      bool
	)
	fs.StringVar(&modelID, "model", "", "model id from the model catalog (required)")
	fs.StringVar(&gpuSpec, "gpus", "", `setup list, e.g. "rtx-4090,rtx-4090" or "rtx-3090:2" (required)`)
	fs.IntVar(&contextLen, "context", 0, "context length in tokens (required)")
	defaults := tensorfit.DefaultOptions()
	fs.IntVar(&batch, "batch", tensorfit.DefaultBatch, "number of concurrent sequences")
	fs.StringVar(&quant, "quant", "all", `weight format id, or "all"`)
	fs.StringVar(&candidates, "candidates", "", "comma-separated GPU ids to consider for the cheapest set (default: whole GPU catalog)")
	fs.IntVar(&maxGPUs, "max-gpus", tensorfit.DefaultMaxGPUs, "largest homogeneous GPU set to try for the cheapest fit")
	fs.BoolVar(&asJSON, "json", false, "print machine-readable JSON instead of the table")
	fs.Float64Var(&reserve, "reserve", defaults.ReservePercent, "percent of each GPU's VRAM held back as headroom")
	fs.Int64Var(&overheadMiB, "overhead-mib", defaults.FrameworkOverheadMiB, "framework overhead per GPU in MiB")
	fs.IntVar(&prefill, "prefill-chunk", defaults.PrefillChunk, "tokens processed in one prefill forward pass")
	fs.Float64Var(&actFactor, "activation-factor", defaults.ActivationElementsPerHidden, "activation elements per hidden element at peak")
	fs.Float64Var(&tpEff, "tp-efficiency", defaults.TPEfficiency, "bandwidth efficiency factor applied per extra tensor-parallel rank")
	fs.StringVar(&modelsPath, "model-catalog", "", "path to a model catalog JSON file (default: embedded)")
	fs.StringVar(&gpusPath, "gpu-catalog", "", "path to a GPU catalog JSON file (default: embedded)")
	fs.StringVar(&quantsPath, "quant-catalog", "", "path to a quant catalog JSON file (default: embedded)")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "Usage: tensorfit plan -model <id> -gpus <list> -context <tokens> [flags]")
		fmt.Fprintln(stderr)
		fmt.Fprintln(stderr, "Evaluate each weight format on the given setup and search for the cheapest set that fits.")
		fmt.Fprintln(stderr)
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() > 0 {
		fmt.Fprintf(stderr, "tensorfit plan: unexpected argument %q\n", fs.Arg(0))
		return 2
	}
	if strings.TrimSpace(modelID) == "" {
		fmt.Fprintln(stderr, "tensorfit plan: -model is required")
		return 2
	}
	if strings.TrimSpace(gpuSpec) == "" {
		fmt.Fprintln(stderr, "tensorfit plan: -gpus is required")
		return 2
	}
	if contextLen < 1 {
		fmt.Fprintln(stderr, "tensorfit plan: -context must be at least 1")
		return 2
	}
	allocs, err := tensorfit.ParseGPUAllocations(gpuSpec)
	if err != nil {
		fmt.Fprintf(stderr, "tensorfit plan: -gpus: %v\n", err)
		return 2
	}
	cands, err := tensorfit.ParseIDList(candidates)
	if err != nil {
		fmt.Fprintf(stderr, "tensorfit plan: -candidates: %v\n", err)
		return 2
	}
	cat, err := tensorfit.LoadCatalogFromPaths(modelsPath, gpusPath, quantsPath)
	if err != nil {
		fmt.Fprintf(stderr, "tensorfit plan: %v\n", err)
		return 1
	}
	ranks := 0
	for _, a := range allocs {
		if a.Count > tensorfit.MaxRanks-ranks {
			fmt.Fprintf(stderr, "tensorfit plan: -gpus: setup has more than %d ranks\n", tensorfit.MaxRanks)
			return 2
		}
		ranks += a.Count
	}
	opts := tensorfit.Options{
		ReservePercent:              reserve,
		FrameworkOverheadMiB:        overheadMiB,
		PrefillChunk:                prefill,
		ActivationElementsPerHidden: actFactor,
		TPEfficiency:                tpEff,
	}
	if batch < 1 || batch > tensorfit.MaxBatchSize {
		fmt.Fprintf(stderr, "tensorfit plan: -batch must be between 1 and %d\n", tensorfit.MaxBatchSize)
		return 2
	}
	if maxGPUs < 1 || maxGPUs > tensorfit.MaxCheapestGPUs {
		fmt.Fprintf(stderr, "tensorfit plan: -max-gpus must be between 1 and %d\n", tensorfit.MaxCheapestGPUs)
		return 2
	}
	if err := tensorfit.ValidateOptions(opts); err != nil {
		fmt.Fprintf(stderr, "tensorfit plan: %v\n", err)
		return 2
	}
	res, err := tensorfit.Plan(cat, tensorfit.PlanInput{
		ModelID:    modelID,
		GPUs:       allocs,
		Context:    contextLen,
		Batch:      batch,
		Quant:      quant,
		Candidates: cands,
		MaxGPUs:    maxGPUs,
		Options:    opts,
	})
	if err != nil {
		fmt.Fprintf(stderr, "tensorfit plan: %v\n", err)
		return 1
	}
	if asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		enc.SetEscapeHTML(false)
		if err := enc.Encode(res); err != nil {
			fmt.Fprintf(stderr, "tensorfit plan: write JSON: %v\n", err)
			return 1
		}
		return 0
	}
	if _, err := io.WriteString(stdout, tensorfit.FormatPlan(res)); err != nil {
		fmt.Fprintf(stderr, "tensorfit plan: write output: %v\n", err)
		return 1
	}
	return 0
}

func runServe(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(stderr)

	var (
		addr       string
		modelsPath string
		gpusPath   string
		quantsPath string
	)
	fs.StringVar(&addr, "addr", "127.0.0.1:8080", "listen address (host:port)")
	fs.StringVar(&modelsPath, "model-catalog", "", "path to a model catalog JSON file (default: embedded)")
	fs.StringVar(&gpusPath, "gpu-catalog", "", "path to a GPU catalog JSON file (default: embedded)")
	fs.StringVar(&quantsPath, "quant-catalog", "", "path to a quant catalog JSON file (default: embedded)")
	fs.Usage = func() {
		fmt.Fprintln(stderr, "Usage: tensorfit serve [-addr <host:port>] [flags]")
		fmt.Fprintln(stderr)
		fmt.Fprintln(stderr, "Serve POST /v1/plan over HTTP. Stop with Ctrl+C or SIGTERM.")
		fmt.Fprintln(stderr)
		fs.PrintDefaults()
	}
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return 2
	}
	if fs.NArg() > 0 {
		fmt.Fprintf(stderr, "tensorfit serve: unexpected argument %q\n", fs.Arg(0))
		return 2
	}
	if strings.TrimSpace(addr) == "" {
		fmt.Fprintln(stderr, "tensorfit serve: -addr is required")
		return 2
	}
	cat, err := tensorfit.LoadCatalogFromPaths(modelsPath, gpusPath, quantsPath)
	if err != nil {
		fmt.Fprintf(stderr, "tensorfit serve: %v\n", err)
		return 1
	}
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		fmt.Fprintf(stderr, "tensorfit serve: listen on %s: %v\n", addr, err)
		return 1
	}
	srv := &http.Server{
		Handler:           tensorfit.NewHandler(cat),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       15 * time.Second,
		WriteTimeout:      30 * time.Second,
		IdleTimeout:       60 * time.Second,
	}
	fmt.Fprintf(stdout, "tensorfit listening on http://%s\n", ln.Addr().String())

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	serveErr := make(chan error, 1)
	go func() {
		serveErr <- srv.Serve(ln)
	}()

	select {
	case err := <-serveErr:
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			fmt.Fprintf(stderr, "tensorfit serve: %v\n", err)
			return 1
		}
		return 0
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		if err := srv.Shutdown(shutdownCtx); err != nil {
			_ = srv.Close()
			fmt.Fprintf(stderr, "tensorfit serve: shutdown: %v\n", err)
			return 1
		}
		if err := <-serveErr; err != nil && !errors.Is(err, http.ErrServerClosed) {
			fmt.Fprintf(stderr, "tensorfit serve: %v\n", err)
			return 1
		}
		return 0
	}
}
