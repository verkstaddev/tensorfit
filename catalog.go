package tensorfit

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"strings"
)

// SchemaVersion is the version of the catalog and output schemas.
const SchemaVersion = 1

// Catalog limits keep all memory arithmetic inside int64 without overflow.
// They are far above any model or GPU that fits in a single cluster.
const (
	maxParameters = int64(10_000_000_000_000)
	maxLayers     = 512
	maxHiddenSize = 100_000
	maxHeads      = 1024
	maxKVHeads    = 256
	maxHeadDim    = 4096
	maxVocabSize  = 10_000_000
	maxContext    = 4_000_000
	maxVRAMMiB    = int64(10_000_000)
	maxBandwidth  = 1_000_000.0
	maxPriceUSD   = 1_000_000_000.0
	maxGroupSize  = 1_000_000
	maxMetaBytes  = 64
)

var idPattern = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{0,63}$`)

// Model describes the architecture fields needed for memory planning.
type Model struct {
	ID             string `json:"id"`
	Name           string `json:"name"`
	Parameters     int64  `json:"parameters"`
	Layers         int    `json:"layers"`
	HiddenSize     int    `json:"hidden_size"`
	AttentionHeads int    `json:"attention_heads"`
	KVHeads        int    `json:"kv_heads"`
	HeadDim        int    `json:"head_dim"`
	VocabSize      int    `json:"vocab_size"`
	MaxContext     int    `json:"max_context"`
	// SlidingWindow and LocalLayers describe hybrid attention. A value of
	// zero for LocalLayers means every layer keeps a full KV cache.
	SlidingWindow int `json:"sliding_window,omitempty"`
	LocalLayers   int `json:"local_layers,omitempty"`
}

// GPU describes one accelerator model.
type GPU struct {
	ID                 string  `json:"id"`
	Name               string  `json:"name"`
	VRAMMiB            int64   `json:"vram_mib"`
	MemoryBandwidthGBs float64 `json:"memory_bandwidth_gbs"`
	ComputeClass       string  `json:"compute_class"`
	PriceUSD           float64 `json:"price_usd"`
}

// Quant describes a weight format. GroupSize is the number of weights that
// share one scale and one zero-point value. Metadata bytes are stored per
// group. GroupSize zero means no group metadata.
type Quant struct {
	ID         string `json:"id"`
	Name       string `json:"name"`
	Bits       int    `json:"bits"`
	GroupSize  int    `json:"group_size"`
	ScaleBytes int    `json:"scale_bytes"`
	ZeroBytes  int    `json:"zero_bytes"`
}

// EffectiveBits returns the average bits per weight, including group metadata.
func (q Quant) EffectiveBits() float64 {
	if q.GroupSize == 0 {
		return float64(q.Bits)
	}
	return float64(q.Bits) + 8*float64(q.ScaleBytes+q.ZeroBytes)/float64(q.GroupSize)
}

type modelsFile struct {
	SchemaVersion int     `json:"schema_version"`
	Models        []Model `json:"models"`
}

type gpusFile struct {
	SchemaVersion int   `json:"schema_version"`
	GPUs          []GPU `json:"gpus"`
}

type quantsFile struct {
	SchemaVersion int     `json:"schema_version"`
	Quants        []Quant `json:"quants"`
}

// Catalog is a validated, read-only set of models, GPUs and formats.
// The accessors return copies, so callers cannot break the lookup tables.
type Catalog struct {
	models []Model
	gpus   []GPU
	quants []Quant

	modelByID map[string]int
	gpuByID   map[string]int
	quantByID map[string]int
}

// NewCatalog validates the entries and builds lookup tables.
func NewCatalog(models []Model, gpus []GPU, quants []Quant) (*Catalog, error) {
	c := &Catalog{
		models:    append([]Model(nil), models...),
		gpus:      append([]GPU(nil), gpus...),
		quants:    append([]Quant(nil), quants...),
		modelByID: make(map[string]int, len(models)),
		gpuByID:   make(map[string]int, len(gpus)),
		quantByID: make(map[string]int, len(quants)),
	}
	if len(c.models) == 0 {
		return nil, errors.New("models: at least one model is required")
	}
	if len(c.gpus) == 0 {
		return nil, errors.New("gpus: at least one GPU is required")
	}
	if len(c.quants) == 0 {
		return nil, errors.New("quants: at least one quant is required")
	}
	for i, m := range c.models {
		if err := validateModel(m); err != nil {
			return nil, fmt.Errorf("models[%d] (%q): %w", i, m.ID, err)
		}
		if _, exists := c.modelByID[m.ID]; exists {
			return nil, fmt.Errorf("models[%d]: duplicate id %q", i, m.ID)
		}
		c.modelByID[m.ID] = i
	}
	for i, g := range c.gpus {
		if err := validateGPU(g); err != nil {
			return nil, fmt.Errorf("gpus[%d] (%q): %w", i, g.ID, err)
		}
		if _, exists := c.gpuByID[g.ID]; exists {
			return nil, fmt.Errorf("gpus[%d]: duplicate id %q", i, g.ID)
		}
		c.gpuByID[g.ID] = i
	}
	for i, q := range c.quants {
		if err := validateQuant(q); err != nil {
			return nil, fmt.Errorf("quants[%d] (%q): %w", i, q.ID, err)
		}
		if _, exists := c.quantByID[q.ID]; exists {
			return nil, fmt.Errorf("quants[%d]: duplicate id %q", i, q.ID)
		}
		c.quantByID[q.ID] = i
	}
	return c, nil
}

func validateID(kind, id string) error {
	if !idPattern.MatchString(id) {
		return fmt.Errorf("%s id must match %s", kind, idPattern.String())
	}
	return nil
}

func validateName(name string) error {
	if strings.TrimSpace(name) == "" {
		return errors.New("name is required")
	}
	if len(name) > 160 {
		return errors.New("name is longer than 160 bytes")
	}
	return nil
}

func validateModel(m Model) error {
	if err := validateID("model", m.ID); err != nil {
		return err
	}
	if err := validateName(m.Name); err != nil {
		return err
	}
	if m.Parameters <= 0 || m.Parameters > maxParameters {
		return fmt.Errorf("parameters must be between 1 and %d", maxParameters)
	}
	if m.Layers <= 0 || m.Layers > maxLayers {
		return fmt.Errorf("layers must be between 1 and %d", maxLayers)
	}
	if m.HiddenSize <= 0 || m.HiddenSize > maxHiddenSize {
		return fmt.Errorf("hidden_size must be between 1 and %d", maxHiddenSize)
	}
	if m.AttentionHeads <= 0 || m.AttentionHeads > maxHeads {
		return fmt.Errorf("attention_heads must be between 1 and %d", maxHeads)
	}
	if m.KVHeads <= 0 || m.KVHeads > maxKVHeads {
		return fmt.Errorf("kv_heads must be between 1 and %d", maxKVHeads)
	}
	if m.KVHeads > m.AttentionHeads {
		return errors.New("kv_heads cannot exceed attention_heads")
	}
	if m.HeadDim <= 0 || m.HeadDim > maxHeadDim {
		return fmt.Errorf("head_dim must be between 1 and %d", maxHeadDim)
	}
	if m.VocabSize <= 0 || m.VocabSize > maxVocabSize {
		return fmt.Errorf("vocab_size must be between 1 and %d", maxVocabSize)
	}
	if m.MaxContext <= 0 || m.MaxContext > maxContext {
		return fmt.Errorf("max_context must be between 1 and %d", maxContext)
	}
	if m.LocalLayers < 0 || m.LocalLayers > m.Layers {
		return fmt.Errorf("local_layers must be between 0 and layers (%d)", m.Layers)
	}
	if m.LocalLayers == 0 && m.SlidingWindow != 0 {
		return errors.New("sliding_window requires local_layers")
	}
	if m.LocalLayers > 0 && m.SlidingWindow <= 0 {
		return errors.New("local_layers requires a positive sliding_window")
	}
	if m.SlidingWindow > maxContext {
		return fmt.Errorf("sliding_window must be at most %d", maxContext)
	}
	return nil
}

func validateGPU(g GPU) error {
	if err := validateID("gpu", g.ID); err != nil {
		return err
	}
	if err := validateName(g.Name); err != nil {
		return err
	}
	if g.VRAMMiB <= 0 || g.VRAMMiB > maxVRAMMiB {
		return fmt.Errorf("vram_mib must be between 1 and %d", maxVRAMMiB)
	}
	if math.IsNaN(g.MemoryBandwidthGBs) || math.IsInf(g.MemoryBandwidthGBs, 0) || g.MemoryBandwidthGBs <= 0 || g.MemoryBandwidthGBs > maxBandwidth {
		return fmt.Errorf("memory_bandwidth_gbs must be greater than 0 and at most %.0f", maxBandwidth)
	}
	if strings.TrimSpace(g.ComputeClass) == "" {
		return errors.New("compute_class is required")
	}
	if len(g.ComputeClass) > 32 {
		return errors.New("compute_class is longer than 32 bytes")
	}
	if math.IsNaN(g.PriceUSD) || math.IsInf(g.PriceUSD, 0) || g.PriceUSD < 0 || g.PriceUSD > maxPriceUSD {
		return fmt.Errorf("price_usd must be between 0 and %.0f", maxPriceUSD)
	}
	return nil
}

func validateQuant(q Quant) error {
	if err := validateID("quant", q.ID); err != nil {
		return err
	}
	if err := validateName(q.Name); err != nil {
		return err
	}
	if q.Bits < 1 || q.Bits > 64 {
		return errors.New("bits must be between 1 and 64")
	}
	if q.GroupSize < 0 || q.GroupSize > maxGroupSize {
		return fmt.Errorf("group_size must be between 0 and %d", maxGroupSize)
	}
	if q.ScaleBytes < 0 || q.ScaleBytes > maxMetaBytes || q.ZeroBytes < 0 || q.ZeroBytes > maxMetaBytes {
		return fmt.Errorf("scale_bytes and zero_bytes must be between 0 and %d", maxMetaBytes)
	}
	if q.GroupSize == 0 && (q.ScaleBytes != 0 || q.ZeroBytes != 0) {
		return errors.New("group_size 0 requires scale_bytes and zero_bytes to be 0")
	}
	if q.ID == "all" {
		return errors.New(`quant id "all" is reserved`)
	}
	return nil
}

// Models returns a copy of the model list.
func (c *Catalog) Models() []Model { return append([]Model(nil), c.models...) }

// GPUs returns a copy of the GPU list.
func (c *Catalog) GPUs() []GPU { return append([]GPU(nil), c.gpus...) }

// Quants returns a copy of the quant list.
func (c *Catalog) Quants() []Quant { return append([]Quant(nil), c.quants...) }

// Model returns the model with the given id.
func (c *Catalog) Model(id string) (Model, bool) {
	i, ok := c.modelByID[id]
	if !ok {
		return Model{}, false
	}
	return c.models[i], true
}

// GPU returns the GPU with the given id.
func (c *Catalog) GPU(id string) (GPU, bool) {
	i, ok := c.gpuByID[id]
	if !ok {
		return GPU{}, false
	}
	return c.gpus[i], true
}

// Quant returns the format with the given id.
func (c *Catalog) Quant(id string) (Quant, bool) {
	i, ok := c.quantByID[id]
	if !ok {
		return Quant{}, false
	}
	return c.quants[i], true
}

// LoadCatalog parses and validates three catalog documents.
func LoadCatalog(modelsJSON, gpusJSON, quantsJSON []byte) (*Catalog, error) {
	var mf modelsFile
	if err := decodeStrict(modelsJSON, &mf); err != nil {
		return nil, fmt.Errorf("models: %w", err)
	}
	if mf.SchemaVersion != SchemaVersion {
		return nil, fmt.Errorf("models: unsupported schema_version %d (want %d)", mf.SchemaVersion, SchemaVersion)
	}
	var gf gpusFile
	if err := decodeStrict(gpusJSON, &gf); err != nil {
		return nil, fmt.Errorf("gpus: %w", err)
	}
	if gf.SchemaVersion != SchemaVersion {
		return nil, fmt.Errorf("gpus: unsupported schema_version %d (want %d)", gf.SchemaVersion, SchemaVersion)
	}
	var qf quantsFile
	if err := decodeStrict(quantsJSON, &qf); err != nil {
		return nil, fmt.Errorf("quants: %w", err)
	}
	if qf.SchemaVersion != SchemaVersion {
		return nil, fmt.Errorf("quants: unsupported schema_version %d (want %d)", qf.SchemaVersion, SchemaVersion)
	}
	return NewCatalog(mf.Models, gf.GPUs, qf.Quants)
}

// LoadCatalogFromPaths loads catalog files. An empty path selects the
// embedded default for that document.
func LoadCatalogFromPaths(modelsPath, gpusPath, quantsPath string) (*Catalog, error) {
	read := func(name, path string, fallback []byte) ([]byte, error) {
		if path == "" {
			return fallback, nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, fmt.Errorf("read %s catalog %q: %w", name, path, err)
		}
		return data, nil
	}
	modelsJSON, err := read("model", modelsPath, embeddedModels)
	if err != nil {
		return nil, err
	}
	gpusJSON, err := read("GPU", gpusPath, embeddedGPUs)
	if err != nil {
		return nil, err
	}
	quantsJSON, err := read("quant", quantsPath, embeddedQuants)
	if err != nil {
		return nil, err
	}
	return LoadCatalog(modelsJSON, gpusJSON, quantsJSON)
}

func decodeStrict(data []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(dst); err != nil {
		return err
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		if err == nil {
			return errors.New("unexpected trailing JSON value")
		}
		return fmt.Errorf("unexpected trailing data: %w", err)
	}
	return nil
}
