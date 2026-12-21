package tensorfit

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFormatPlanMatchesGolden(t *testing.T) {
	t.Parallel()
	cat := syntheticCatalogForTest(t)
	res, err := Plan(cat, PlanInput{
		ModelID: "test-8b", GPUs: []GPUAllocation{{ID: "small", Count: 2}},
		Context: 32, Batch: 1, Quant: "all", MaxGPUs: 4, Options: syntheticOptions(),
	})
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	got := FormatPlan(res)
	wantBytes, err := os.ReadFile(filepath.Join("testdata", "plan_synthetic.golden"))
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	want := string(wantBytes)
	if got != want {
		t.Errorf("FormatPlan output differs from testdata/plan_synthetic.golden\n--- got ---\n%s\n--- want ---\n%s", got, want)
	}
}

func TestFormatPlanSinglesAndEmptyCheapest(t *testing.T) {
	t.Parallel()
	cat := syntheticCatalogForTest(t)
	res, err := Plan(cat, PlanInput{
		ModelID: "test-8b", GPUs: []GPUAllocation{{ID: "mid", Count: 1}},
		Context: 32, Batch: 1, Quant: "q4", Candidates: []string{"mid"}, MaxGPUs: 1, Options: syntheticOptions(),
	})
	if err != nil {
		t.Fatalf("Plan: %v", err)
	}
	// One 10 GiB mid card fits q4, but it is the only candidate and the setup
	// has one rank, so the cheap search succeeds, while a second plan with
	// fp16 shows the "none" path.
	out := FormatPlan(res)
	for _, want := range []string{
		"Setup: 1x Mid GPU (10.00 GiB total, 1 tensor-parallel rank)",
		"Cheapest sets at context 32, batch 1 (up to 1 GPU; 1 candidate GPU type)",
		"Cheapest overall: q4 on 1x Mid GPU, $200",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output missing %q\n%s", want, out)
		}
	}
	if !strings.Contains(out, "Tensor parallel split") || !strings.Contains(out, "q4        0  Mid GPU") {
		t.Errorf("single-rank plan should print its split row\n%s", out)
	}

	noFit, err := Plan(cat, PlanInput{
		ModelID: "test-8b", GPUs: []GPUAllocation{{ID: "small", Count: 1}},
		Context: 32, Batch: 1, Quant: "fp16", Candidates: []string{"mid"}, MaxGPUs: 1, Options: syntheticOptions(),
	})
	if err != nil {
		t.Fatalf("Plan no fit: %v", err)
	}
	if noFit.Results[0].Fits {
		t.Fatal("fp16 on one 8 GiB card should not fit at 32 tokens")
	}
	out = FormatPlan(noFit)
	var firstRow string
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, "fp16 ") {
			firstRow = line
			break
		}
	}
	fields := strings.Fields(firstRow)
	if len(fields) < 4 || fields[0] != "fp16" || fields[1] != "no" || fields[2] != "none" || fields[len(fields)-1] != "n/a" {
		t.Errorf("no-fit summary row = %q", firstRow)
	}
	for _, want := range []string{
		"fp16   none",
		"Cheapest overall: none found within 1 GPU",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("no-fit output missing %q\n%s", want, out)
		}
	}
	if !strings.Contains(out, "Tensor parallel split") {
		t.Errorf("single-rank no-fit plan should print the split table\n%s", out)
	}
}

func TestFormatHelpers(t *testing.T) {
	t.Parallel()
	intCases := []struct {
		in   int64
		want string
	}{
		{0, "0"}, {7, "7"}, {999, "999"}, {1000, "1,000"}, {8192, "8,192"},
		{131072, "131,072"}, {1234567890, "1,234,567,890"}, {-1234, "-1,234"}, {-999, "-999"},
	}
	for _, tc := range intCases {
		if got := commaInt(tc.in); got != tc.want {
			t.Errorf("commaInt(%d) = %q, want %q", tc.in, got, tc.want)
		}
	}

	strCases := []struct {
		in, want string
	}{
		{"12", "12"}, {"1234", "1,234"}, {"1234.5", "1,234.5"}, {"-1234.50", "-1,234.50"},
		{"1234567.891", "1,234,567.891"}, {"0.00", "0.00"},
	}
	for _, tc := range strCases {
		if got := addThousands(tc.in); got != tc.want {
			t.Errorf("addThousands(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	usdCases := []struct {
		in   float64
		want string
	}{
		{0, "$0"}, {280, "$280"}, {1120, "$1,120"}, {32000, "$32,000"},
		{1120.5, "$1,120.50"}, {1234.567, "$1,234.57"}, {99.999, "$100.00"},
	}
	for _, tc := range usdCases {
		if got := formatUSD(tc.in); got != tc.want {
			t.Errorf("formatUSD(%v) = %q, want %q", tc.in, got, tc.want)
		}
	}

	gibCases := []struct {
		in   int64
		want string
	}{
		{0, "0.00 GiB"}, {1 << 30, "1.00 GiB"}, {1 << 29, "0.50 GiB"}, {-(1 << 30), "-1.00 GiB"},
		{16_007_340_032, "14.91 GiB"},
	}
	for _, tc := range gibCases {
		if got := formatGiB(tc.in); got != tc.want {
			t.Errorf("formatGiB(%d) = %q, want %q", tc.in, got, tc.want)
		}
	}

	if got := formatRate(1234.56); got != "1,234.6" {
		t.Errorf("formatRate = %q", got)
	}
	if got := formatRate(0.05); got != "0.1" {
		t.Errorf("formatRate small = %q", got)
	}
	if yesNo(true) != "yes" || yesNo(false) != "no" {
		t.Error("yesNo is wrong")
	}
	if gpuCount(1) != "1 GPU" || gpuCount(2) != "2 GPUs" || candidateTypes(1) != "1 candidate GPU type" || candidateTypes(3) != "3 candidate GPU types" {
		t.Error("plural helpers are wrong")
	}
	if rankPhrase(1) != "1 tensor-parallel rank" || rankPhrase(2) != "2 tensor-parallel ranks" {
		t.Error("rankPhrase is wrong")
	}

	gpus := []RankGPU{
		{ID: "a", Name: "Card A"}, {ID: "b", Name: "Card B"}, {ID: "a", Name: "Card A"},
	}
	if got := describeSetup(gpus); got != "2x Card A + 1x Card B" {
		t.Errorf("describeSetup = %q", got)
	}
}
