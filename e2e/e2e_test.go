package e2e

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	tensorfit "github.com/verkstaddev/tensorfit"
)

var binaryPath string

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "tensorfit-e2e-")
	if err != nil {
		fmt.Fprintln(os.Stderr, "e2e: temp dir:", err)
		os.Exit(1)
	}
	binaryPath = filepath.Join(dir, "tensorfit")
	build := exec.Command("go", "build", "-o", binaryPath, "./cmd/tensorfit")
	build.Dir = ".."
	if out, err := build.CombinedOutput(); err != nil {
		fmt.Fprintf(os.Stderr, "e2e: build CLI: %v\n%s", err, out)
		_ = os.RemoveAll(dir)
		os.Exit(1)
	}
	code := m.Run()
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

// runCLI executes the built binary from the module root.
func runCLI(t *testing.T, args ...string) (stdout, stderr string, exitCode int) {
	t.Helper()
	cmd := exec.Command(binaryPath, args...)
	cmd.Dir = ".."
	var out, errOut bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &errOut
	err := cmd.Run()
	if err == nil {
		return out.String(), errOut.String(), 0
	}
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) {
		return out.String(), errOut.String(), exitErr.ExitCode()
	}
	t.Fatalf("run %v: %v", args, err)
	return "", "", -1
}

func near(got, want, tol float64) bool {
	return math.Abs(got-want) <= tol
}

func TestE2EPlanJSON(t *testing.T) {
	out, errOut, code := runCLI(t, "plan", "-model", "llama-3.1-8b", "-gpus", "rtx-4090", "-context", "8192", "-json")
	if code != 0 {
		t.Fatalf("exit %d, stderr: %s", code, errOut)
	}
	if errOut != "" {
		t.Errorf("unexpected stderr: %q", errOut)
	}
	var res tensorfit.PlanResult
	if err := json.Unmarshal([]byte(out), &res); err != nil {
		t.Fatalf("stdout is not one JSON plan: %v\n%s", err, out)
	}
	if res.SchemaVersion != 1 || res.Model.ID != "llama-3.1-8b" || res.Setup.Ranks != 1 ||
		res.Setup.CapacityBytes != 25_769_803_776 || res.Request.Context != 8192 || res.Request.Batch != 1 {
		t.Fatalf("unexpected header: schema %d model %q ranks %d context %d", res.SchemaVersion, res.Model.ID, res.Setup.Ranks, res.Request.Context)
	}
	if len(res.Results) != 4 {
		t.Fatalf("results = %d, want 4", len(res.Results))
	}
	for i, id := range []string{"fp16", "int8", "q4", "q5"} {
		if res.Results[i].Quant.ID != id || !res.Results[i].Fits {
			t.Errorf("result %d = %s fits %v, want %s fits", i, res.Results[i].Quant.ID, res.Results[i].Fits, id)
		}
	}
	fp16, q4 := res.Results[0], res.Results[2]
	if fp16.MaxContext != 59765 || fp16.Memory.WeightsBytes != 16_060_522_496 || fp16.Memory.KVCacheBytes != 1_073_741_824 {
		t.Errorf("fp16 = max %d weights %d kv %d", fp16.MaxContext, fp16.Memory.WeightsBytes, fp16.Memory.KVCacheBytes)
	}
	if q4.MaxContext != 131072 || q4.Memory.WeightsBytes != 4_266_076_288 || !near(q4.TokensPerSec, 188.7704747348518, 1e-6) {
		t.Errorf("q4 = max %d weights %d tps %.9f", q4.MaxContext, q4.Memory.WeightsBytes, q4.TokensPerSec)
	}
	c := res.CheapestFit
	if c == nil || c.Quant != "q4" || c.GPU != "rtx-3060" || c.Count != 1 || c.TotalPriceUSD != 280 || !near(c.TokensPerSec, 67.4180266910185, 1e-6) {
		t.Errorf("cheapest fit = %+v", c)
	}
}

func TestE2ETableOutput(t *testing.T) {
	out, errOut, code := runCLI(t, "plan", "-model", "qwen2.5-32b", "-gpus", "rtx-4090:2", "-context", "32768")
	if code != 0 {
		t.Fatalf("exit %d, stderr: %s", code, errOut)
	}
	if errOut != "" {
		t.Errorf("unexpected stderr: %q", errOut)
	}
	for _, want := range []string{
		"Tensorfit plan",
		"Model: Qwen2.5 32B Instruct (qwen2.5-32b)",
		"Setup: 2x NVIDIA GeForce RTX 4090 (48.00 GiB total, 2 tensor-parallel ranks)",
		"Quant    Fits    Max ctx",
		"Cheapest sets at context 32,768, batch 1 (up to 8 GPUs; 13 candidate GPU types)",
		"Cheapest overall: q4 on 3x NVIDIA GeForce RTX 3060 12GB, $840, est. 33.7 tok/s",
		"Tensor parallel split",
		"fp16      0  NVIDIA GeForce RTX 4090",
		"q4        1  NVIDIA GeForce RTX 4090",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("table output missing %q\n%s", want, out)
		}
	}
	// fp16 does not fit on this setup; the table must say so and give no rate.
	var fp16Row string
	for _, line := range strings.Split(out, "\n") {
		if strings.HasPrefix(line, "fp16 ") && strings.Contains(line, "GiB") {
			fp16Row = line
			break
		}
	}
	fields := strings.Fields(fp16Row)
	if len(fields) < 4 || fields[0] != "fp16" || fields[1] != "no" || fields[len(fields)-1] != "n/a" {
		t.Errorf("fp16 table row = %q", fp16Row)
	}
}

func TestE2ECustomModelCatalog(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "models.json")
	custom := `{
	  "schema_version": 1,
	  "models": [{
	    "id": "tiny-test", "name": "Tiny Test", "parameters": 1000000000, "layers": 2,
	    "hidden_size": 256, "attention_heads": 4, "kv_heads": 2, "head_dim": 64,
	    "vocab_size": 1000, "max_context": 512
	  }]
	}`
	if err := os.WriteFile(modelPath, []byte(custom), 0o600); err != nil {
		t.Fatal(err)
	}
	out, errOut, code := runCLI(t, "plan", "-model", "tiny-test", "-model-catalog", modelPath, "-gpus", "rtx-4090", "-context", "128", "-quant", "q4", "-json")
	if code != 0 {
		t.Fatalf("exit %d, stderr: %s", code, errOut)
	}
	var res tensorfit.PlanResult
	if err := json.Unmarshal([]byte(out), &res); err != nil {
		t.Fatalf("decode output: %v\n%s", err, out)
	}
	if res.Model.ID != "tiny-test" || res.Model.Parameters != 1_000_000_000 {
		t.Errorf("custom model = %+v", res.Model)
	}
	if len(res.Results) != 1 || res.Results[0].Quant.ID != "q4" || !res.Results[0].Fits || res.Results[0].Memory.WeightsBytes != 531_250_000 {
		t.Errorf("custom result = %+v", res.Results)
	}
	// The other two catalog files stayed on their embedded defaults.
	if len(res.Request.CandidateGPUs) != 13 {
		t.Errorf("candidate GPUs = %d, want 13 embedded GPUs", len(res.Request.CandidateGPUs))
	}
}

func TestE2ECLIUsageErrors(t *testing.T) {
	cases := []struct {
		name     string
		args     []string
		wantCode int
		wantErr  string
	}{
		{"no command", nil, 2, "Usage:"},
		{"unknown command", []string{"nonsense"}, 2, `unknown command "nonsense"`},
		{"plan missing model", []string{"plan", "-gpus", "rtx-4090", "-context", "8192"}, 2, "-model is required"},
		{"plan missing gpus", []string{"plan", "-model", "llama-3.1-8b", "-context", "8192"}, 2, "-gpus is required"},
		{"plan missing context", []string{"plan", "-model", "llama-3.1-8b", "-gpus", "rtx-4090"}, 2, "-context must be at least 1"},
		{"plan bad gpu spec", []string{"plan", "-model", "llama-3.1-8b", "-gpus", "rtx-4090:0", "-context", "8192"}, 2, "count must be a positive integer"},
		{"plan plus gpu count", []string{"plan", "-model", "llama-3.1-8b", "-gpus", "rtx-4090:+1", "-context", "8192"}, 2, "count must be a positive integer"},
		{"plan unknown quant", []string{"plan", "-model", "llama-3.1-8b", "-gpus", "rtx-4090", "-context", "8192", "-quant", "q8"}, 1, `unknown quant "q8"`},
		{"plan extra argument", []string{"plan", "-model", "llama-3.1-8b", "-gpus", "rtx-4090", "-context", "8192", "extra"}, 2, "unexpected argument"},
		{"plan unknown flag", []string{"plan", "-bogus"}, 2, "flag provided but not defined"},
		{"plan unknown model", []string{"plan", "-model", "nope", "-gpus", "rtx-4090", "-context", "8192"}, 1, `unknown model "nope"`},
		{"plan context too large", []string{"plan", "-model", "llama-3.1-8b", "-gpus", "rtx-4090", "-context", "200000"}, 1, "context must be between 1 and 131072"},
		{"plan bad option", []string{"plan", "-model", "llama-3.1-8b", "-gpus", "rtx-4090", "-context", "8192", "-reserve", "99"}, 2, "options.reserve_percent"},
		{"plan bad batch", []string{"plan", "-model", "llama-3.1-8b", "-gpus", "rtx-4090", "-context", "8192", "-batch", "0"}, 2, "-batch must be between 1 and 256"},
		{"plan bad max gpus", []string{"plan", "-model", "llama-3.1-8b", "-gpus", "rtx-4090", "-context", "8192", "-max-gpus", "65"}, 2, "-max-gpus must be between 1 and 64"},
		{"plan huge gpu count", []string{"plan", "-model", "llama-3.1-8b", "-gpus", "rtx-4090:2,rtx-4090:9223372036854775807", "-context", "8192"}, 2, "more than 256 ranks"},
		{"plan missing catalog", []string{"plan", "-model", "llama-3.1-8b", "-model-catalog", "/definitely/missing.json", "-gpus", "rtx-4090", "-context", "8192"}, 1, "read model catalog"},
		{"serve bad flag", []string{"serve", "-bogus"}, 2, "flag provided but not defined"},
		{"serve extra argument", []string{"serve", "extra"}, 2, "unexpected argument"},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			out, errOut, code := runCLI(t, tc.args...)
			if code != tc.wantCode {
				t.Fatalf("exit = %d, want %d; stdout %q stderr %q", code, tc.wantCode, out, errOut)
			}
			if !strings.Contains(errOut, tc.wantErr) {
				t.Errorf("stderr %q does not contain %q", errOut, tc.wantErr)
			}
			if out != "" {
				t.Errorf("stdout should be empty on error, got %q", out)
			}
		})
	}

	// Help exits 0 and writes usage to stderr through the flag package.
	_, errOut, code := runCLI(t, "plan", "-h")
	if code != 0 || !strings.Contains(errOut, "Usage: tensorfit plan") || !strings.Contains(errOut, "-candidates") {
		t.Errorf("plan -h: exit %d, stderr %q", code, errOut)
	}
	out, _, code := runCLI(t, "help")
	if code != 0 || !strings.Contains(out, "tensorfit plan") || !strings.Contains(out, "tensorfit serve") {
		t.Errorf("help: exit %d, stdout %q", code, out)
	}
}

func TestE2EHTTPServe(t *testing.T) {
	cmd := exec.Command(binaryPath, "serve", "-addr", "127.0.0.1:0")
	cmd.Dir = ".."
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatalf("stdout pipe: %v", err)
	}
	var errOut bytes.Buffer
	cmd.Stderr = &errOut
	if err := cmd.Start(); err != nil {
		t.Fatalf("start server: %v", err)
	}
	t.Cleanup(func() {
		if cmd.ProcessState == nil {
			_ = cmd.Process.Kill()
			_, _ = cmd.Process.Wait()
		}
	})

	line, err := bufio.NewReader(stdout).ReadString('\n')
	if err != nil {
		_ = cmd.Wait()
		t.Fatalf("read listen line: %v; stderr: %s", err, errOut.String())
	}
	line = strings.TrimSpace(line)
	const prefix = "tensorfit listening on "
	if !strings.HasPrefix(line, prefix) {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("unexpected listen line %q; stderr: %s", line, errOut.String())
	}
	baseURL := strings.TrimPrefix(line, prefix)
	if !strings.HasPrefix(baseURL, "http://127.0.0.1:") {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("listen URL = %q, want loopback URL on an ephemeral port", baseURL)
	}

	client := &http.Client{Timeout: 5 * time.Second}
	post := func(body string) (*http.Response, []byte) {
		t.Helper()
		resp, err := client.Post(baseURL+"/v1/plan", "application/json", strings.NewReader(body))
		if err != nil {
			t.Fatalf("POST /v1/plan: %v", err)
		}
		defer resp.Body.Close()
		data, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("read response: %v", err)
		}
		return resp, data
	}

	// A real request through the running CLI server.
	body := `{"model":"llama-3.1-8b","gpus":[{"id":"rtx-4090","count":1}],"context":8192,"quant":"q4"}`
	resp, data := post(body)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, body = %s", resp.StatusCode, data)
	}
	if ct := resp.Header.Get("Content-Type"); ct != "application/json; charset=utf-8" {
		t.Errorf("Content-Type = %q", ct)
	}
	var plan tensorfit.PlanResult
	if err := json.Unmarshal(data, &plan); err != nil {
		t.Fatalf("decode plan: %v\n%s", err, data)
	}
	if plan.Model.ID != "llama-3.1-8b" || len(plan.Results) != 1 || plan.Results[0].Quant.ID != "q4" {
		t.Fatalf("unexpected plan: model %q, %d results", plan.Model.ID, len(plan.Results))
	}
	q4 := plan.Results[0]
	if !q4.Fits || q4.MaxContext != 131072 || q4.Memory.WeightsBytes != 4_266_076_288 || !near(q4.TokensPerSec, 188.7704747348518, 1e-6) {
		t.Errorf("q4 = fits %v max %d weights %d tps %.9f", q4.Fits, q4.MaxContext, q4.Memory.WeightsBytes, q4.TokensPerSec)
	}
	if plan.CheapestFit == nil || plan.CheapestFit.Quant != "q4" || plan.CheapestFit.GPU != "rtx-3060" || plan.CheapestFit.TotalPriceUSD != 280 {
		t.Errorf("cheapest = %+v", plan.CheapestFit)
	}

	// Bad input returns a JSON error, not an HTML page.
	resp, data = post(`{"model":"nope","gpus":[{"id":"rtx-4090"}],"context":8192}`)
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("unknown model status = %d, body = %s", resp.StatusCode, data)
	}
	var env struct {
		Error struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(data, &env); err != nil || env.Error.Code != "invalid_request" || !strings.Contains(env.Error.Message, `unknown model "nope"`) {
		t.Errorf("error envelope = %+v, decode err %v", env, err)
	}

	// The only endpoint is POST /v1/plan.
	getResp, err := client.Get(baseURL + "/v1/plan")
	if err != nil {
		t.Fatalf("GET /v1/plan: %v", err)
	}
	getBody, _ := io.ReadAll(getResp.Body)
	getResp.Body.Close()
	if getResp.StatusCode != http.StatusMethodNotAllowed || getResp.Header.Get("Allow") != "POST" || !strings.Contains(string(getBody), "method_not_allowed") {
		t.Errorf("GET /v1/plan = %d Allow %q body %s", getResp.StatusCode, getResp.Header.Get("Allow"), getBody)
	}
	client.CloseIdleConnections()

	// SIGINT triggers a clean shutdown with exit code 0.
	if err := cmd.Process.Signal(os.Interrupt); err != nil {
		t.Fatalf("signal server: %v", err)
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("server exit after interrupt: %v; stderr: %s", err, errOut.String())
		}
	case <-time.After(10 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatalf("server did not stop after interrupt; stderr: %s", errOut.String())
	}
	if errOut.Len() != 0 {
		t.Errorf("unexpected server stderr: %s", errOut.String())
	}
}
