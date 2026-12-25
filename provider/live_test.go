package provider

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/voocel/litellm"
	"github.com/voocel/litellm/provider/gemini"
	"github.com/voocel/litellm/retry"
)

// TestLive calls vendor APIs, for the targets whose key is set, when
// LITELLM_LIVE=1. With LITELLM_RECORD=1 each passing scenario also saves its
// responses under testdata/live/<provider>/<scenario>, which TestReplay runs
// offline, so a recorded vendor stays tested against its real wire format.
func TestLive(t *testing.T) {
	if os.Getenv("LITELLM_LIVE") != "1" {
		t.Skip("set LITELLM_LIVE=1 to call vendor APIs")
	}
	record := os.Getenv("LITELLM_RECORD") == "1"
	for _, tg := range targets {
		t.Run(tg.provider, func(t *testing.T) {
			key := os.Getenv(tg.keyEnv)
			if key == "" {
				t.Skipf("%s is not set", tg.keyEnv)
			}
			for _, sc := range scenarios {
				t.Run(sc.name, func(t *testing.T) {
					if sc.env != "" && os.Getenv(sc.env) == "" {
						t.Skipf("%s is not set", sc.env)
					}
					rec := &recorder{}
					sc.run(t, newClient(t, tg.provider, Config{APIKey: key, BaseURL: os.Getenv(tg.urlEnv), HTTPClient: rec}), tg)
					if record && !t.Failed() {
						rec.save(t, filepath.Join("testdata", "live", tg.provider, sc.name))
					}
				})
			}
		})
	}
}

// TestReplay runs the scenarios against the recorded responses.
func TestReplay(t *testing.T) {
	for _, tg := range targets {
		for _, sc := range scenarios {
			files, err := filepath.Glob(filepath.Join("testdata", "live", tg.provider, sc.name, "*"))
			if err != nil || len(files) == 0 {
				continue
			}
			t.Run(tg.provider+"/"+sc.name, func(t *testing.T) {
				server := replayServer(t, files)
				sc.run(t, newClient(t, tg.provider, Config{APIKey: "replay", BaseURL: server.URL}), tg)
			})
		}
	}
}

type target struct {
	provider string
	model    string
	keyEnv   string
	urlEnv   string
}

var targets = []target{
	{provider: "aimlapi", model: "deepseek/deepseek-v4.1-flash", keyEnv: "AIMLAPI_API_KEY", urlEnv: "AIMLAPI_BASE_URL"},
	{provider: "anthropic", model: "claude-haiku-4-5", keyEnv: "ANTHROPIC_API_KEY", urlEnv: "ANTHROPIC_BASE_URL"},
	{provider: "deepseek", model: "deepseek-flash", keyEnv: "DEEPSEEK_API_KEY", urlEnv: "DEEPSEEK_BASE_URL"},
	{provider: "gemini", model: "gemini-3.7-flash", keyEnv: "GEMINI_API_KEY", urlEnv: "GEMINI_BASE_URL"},
	{provider: "glm", model: "glm-5.3-flash", keyEnv: "GLM_API_KEY", urlEnv: "GLM_BASE_URL"},
	{provider: "openai", model: "gpt-5-mini", keyEnv: "OPENAI_API_KEY", urlEnv: "OPENAI_BASE_URL"},
	{provider: "openrouter", model: "deepseek/deepseek-v4.1-flash", keyEnv: "OPENROUTER_API_KEY", urlEnv: "OPENROUTER_BASE_URL"},
	{provider: "qwen", model: "qwen3.8-max-0902", keyEnv: "QWEN_API_KEY", urlEnv: "QWEN_BASE_URL"},
}

// scenarios run against every target. A live run of one with env needs that
// variable set; a replay does not.
var scenarios = []struct {
	name string
	run  func(*testing.T, *litellm.Client, target)
	env  string
}{
	{"chat", testChat, ""},
	{"stream", testStream, ""},
	{"tools", testTools, ""},
	{"cache", testCache, ""},
	{"thinking", testThinking, ""},
	{"structured", testStructured, ""},
	{"image", testImage, imageModelEnv},
}

// imageModelEnv names the Gemini model the image scenario asks live.
const imageModelEnv = "LITELLM_GEMINI_IMAGE_MODEL"

func testChat(t *testing.T, c *litellm.Client, tg target) {
	resp, err := c.Chat(callContext(t), request(tg, userText("Reply with the single word: pong")))
	if err != nil {
		t.Fatal(err)
	}
	checkAnswer(t, resp)
}

func testStream(t *testing.T, c *litellm.Client, tg target) {
	stream, err := c.Stream(callContext(t), request(tg, userText("Reply with the single word: pong")))
	if err != nil {
		t.Fatal(err)
	}
	defer stream.Close()
	resp, err := litellm.Collect(stream)
	if err != nil {
		t.Fatal(err)
	}
	checkAnswer(t, resp)
}

// testTools sends the tool call turn back as produced, reasoning state
// included, as vendors that replay reasoning require.
func testTools(t *testing.T, c *litellm.Client, tg target) {
	req := request(tg, userText("What is the weather in Paris right now? Use the tool."))
	req.Tools = []litellm.Tool{{
		Name:        "get_weather",
		Description: "Get the current weather of a city.",
		Parameters:  litellm.Schema(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`),
	}}
	resp, err := c.Chat(callContext(t), req)
	if err != nil {
		t.Fatal(err)
	}
	var call *litellm.ToolUseBlock
	for _, block := range resp.Blocks {
		if b, ok := block.(litellm.ToolUseBlock); ok {
			call = &b
		}
	}
	if resp.FinishReason != litellm.FinishReasonToolCall || call == nil || call.Name != "get_weather" || !json.Valid([]byte(call.Arguments)) {
		t.Fatalf("finish %q, tool call %+v", resp.FinishReason, call)
	}
	checkUsage(t, resp.Usage)
	req.Messages = append(req.Messages,
		litellm.Message{Role: litellm.RoleAssistant, Blocks: resp.Blocks},
		litellm.Message{Role: litellm.RoleTool, Blocks: []litellm.Block{litellm.ToolResultBlock{
			ToolUseID: call.ID,
			Content:   []litellm.Block{litellm.TextBlock{Text: "Sunny, 22°C"}},
		}}},
	)
	final, err := c.Chat(callContext(t), req)
	if err != nil {
		t.Fatal(err)
	}
	checkAnswer(t, final)
}

// testCache sends a long prefix twice. A hit is logged rather than required:
// vendors cache on a best-effort basis.
func testCache(t *testing.T, c *litellm.Client, tg target) {
	var prefix strings.Builder
	for i := range 200 {
		fmt.Fprintf(&prefix, "Fact %d: the Yangtze, about 6,300 km long, is the longest river in China and flows into the East China Sea.\n", i+1)
	}
	system := litellm.Message{Role: litellm.RoleSystem, Blocks: []litellm.Block{
		litellm.TextBlock{Text: prefix.String(), Cache: &litellm.CacheControl{}},
	}}
	req := request(tg, system, userText("In one word, which river is the longest in China?"))
	for range 2 {
		resp, err := c.Chat(callContext(t), req)
		if err != nil {
			t.Fatal(err)
		}
		checkAnswer(t, resp)
		t.Logf("cache read %d, write %d", resp.Usage.CacheReadTokens, resp.Usage.CacheWriteTokens)
	}
}

// testThinking sends the thinking settings the adapter's capabilities say it
// sends, and checks it refuses the others before any call. A model may
// still refuse a setting sent, as one that always thinks refuses Disabled:
// that is logged, not failed.
func testThinking(t *testing.T, c *litellm.Client, tg target) {
	caps, _ := c.Capabilities()
	for _, tc := range []struct {
		name     string
		thinking litellm.Thinking
		sent     bool
	}{
		{"effort", litellm.Thinking{Effort: "high"}, caps.ThinkingEffort},
		{"disabled", litellm.Thinking{Disabled: true}, caps.DisableThinking},
	} {
		req := request(tg, userText("Reply with the single word: pong"))
		req.Thinking = &tc.thinking
		resp, err := c.Chat(callContext(t), req)
		refused := litellm.ErrorTypeOf(err) == litellm.ErrorTypeValidation
		switch {
		case !tc.sent:
			if !refused || fromVendor(err) {
				t.Errorf("%s: undeclared setting gave %v, want a refusal before the call", tc.name, err)
			}
		case refused && fromVendor(err):
			t.Logf("%s: the model refused it: %v", tc.name, err)
		case err != nil:
			t.Errorf("%s: %v", tc.name, err)
		default:
			checkAnswer(t, resp)
		}
	}
}

// fromVendor reports whether err is the vendor's answer, rather than the
// adapter's refusal before the call.
func fromVendor(err error) bool {
	var e *litellm.Error
	return errors.As(err, &e) && e.StatusCode != 0
}

// testStructured asks for JSON of a schema, natively or through the prompt
// fallback, and decodes the answer.
func testStructured(t *testing.T, c *litellm.Client, tg target) {
	format, err := litellm.NewResponseFormatJSONSchema("answer", "The answer.", map[string]any{
		"type":                 "object",
		"properties":           map[string]any{"word": map[string]any{"type": "string"}},
		"required":             []string{"word"},
		"additionalProperties": false,
	})
	if err != nil {
		t.Fatal(err)
	}
	req := request(tg, userText(`Answer with the word "pong".`))
	req.ResponseFormat = format
	resp, err := c.Chat(callContext(t), req)
	if err != nil {
		t.Fatal(err)
	}
	checkAnswer(t, resp)
	var out struct {
		Word string `json:"word"`
	}
	if err := json.Unmarshal([]byte(resp.Text()), &out); err != nil || out.Word == "" {
		t.Fatalf("answer %q: %v", resp.Text(), err)
	}
}

// testImage asks Gemini for an image through its native generationConfig
// field, and checks the reply holds one. A replay answers any model.
func testImage(t *testing.T, c *litellm.Client, tg target) {
	if tg.provider != "gemini" {
		t.Skip("only Gemini returns images")
	}
	options, err := litellm.NewProviderOptions(map[string]any{
		gemini.ProviderOptionGenerationConfig: map[string]any{"responseModalities": []string{"TEXT", "IMAGE"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	req := request(tg, userText("Draw a red circle on a white background."))
	req.Model = cmp.Or(os.Getenv(imageModelEnv), tg.model)
	req.MaxTokens = nil // an image may take more output tokens than the scenarios' cap
	req.ProviderOptions = options
	resp, err := c.Chat(callContext(t), req)
	if err != nil {
		t.Fatal(err)
	}
	images := resp.Images()
	if len(images) == 0 {
		t.Fatalf("no image: finish %q, text %q", resp.FinishReason, resp.Text())
	}
	for _, image := range images {
		if !strings.HasPrefix(image.MIME, "image/") || len(image.Data) == 0 {
			t.Fatalf("image MIME %q, %d bytes", image.MIME, len(image.Data))
		}
	}
	checkUsage(t, resp.Usage)
}

func checkAnswer(t *testing.T, resp *litellm.Response) {
	t.Helper()
	if resp.FinishReason != litellm.FinishReasonStop || strings.TrimSpace(resp.Text()) == "" {
		t.Fatalf("finish %q, text %q", resp.FinishReason, resp.Text())
	}
	checkUsage(t, resp.Usage)
}

func checkUsage(t *testing.T, u litellm.Usage) {
	t.Helper()
	if u.InputTokens == 0 || u.OutputTokens == 0 {
		t.Fatalf("usage %+v lacks input or output tokens", u)
	}
}

// callContext bounds one vendor call, so a stalled vendor fails its scenario.
func callContext(t *testing.T) context.Context {
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Minute)
	t.Cleanup(cancel)
	return ctx
}

func request(tg target, messages ...litellm.Message) litellm.Request {
	// Reasoning models spend part of the cap thinking.
	return litellm.Request{Model: tg.model, Messages: messages, MaxTokens: new(2048)}
}

func userText(text string) litellm.Message {
	return litellm.Message{Role: litellm.RoleUser, Blocks: []litellm.Block{litellm.TextBlock{Text: text}}}
}

func newClient(t *testing.T, name string, cfg Config) *litellm.Client {
	t.Helper()
	p, err := New(name, cfg)
	if err != nil {
		t.Fatal(err)
	}
	c, err := litellm.New(p)
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// recorder sends requests and keeps the bodies of successful responses, in
// order. Request headers, and so keys, are never kept.
type recorder struct {
	bodies [][]byte
	stream []bool
}

// liveHTTP retries the temporary errors vendors shed load with.
var liveHTTP = retry.NewHTTPClient(nil, &retry.Policy{
	MaxAttempts:   5,
	InitialDelay:  2 * time.Second,
	MaxDelay:      20 * time.Second,
	Multiplier:    2,
	MaxRetryAfter: time.Minute,
})

func (r *recorder) Do(req *http.Request) (*http.Response, error) {
	resp, err := liveHTTP.Do(req)
	if err != nil || resp.StatusCode != http.StatusOK {
		return resp, err
	}
	body, err := io.ReadAll(resp.Body)
	resp.Body.Close()
	if err != nil {
		return nil, err
	}
	r.bodies = append(r.bodies, body)
	r.stream = append(r.stream, strings.Contains(resp.Header.Get("Content-Type"), "event-stream"))
	resp.Body = io.NopCloser(bytes.NewReader(body))
	return resp, nil
}

func (r *recorder) save(t *testing.T, dir string) {
	if err := os.RemoveAll(dir); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	for i, body := range r.bodies {
		ext := ".json"
		if r.stream[i] {
			ext = ".sse"
		}
		if err := os.WriteFile(filepath.Join(dir, fmt.Sprintf("%02d%s", i+1, ext)), body, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// replayServer answers each request with the next recorded response.
func replayServer(t *testing.T, files []string) *httptest.Server {
	var (
		mu   sync.Mutex
		next int
	)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		mu.Lock()
		defer mu.Unlock()
		if next == len(files) {
			t.Errorf("request %d has no recorded response", next+1)
			http.Error(w, "no recorded response", http.StatusInternalServerError)
			return
		}
		body, err := os.ReadFile(files[next])
		if err != nil {
			t.Error(err)
			return
		}
		contentType := "application/json"
		if strings.HasSuffix(files[next], ".sse") {
			contentType = "text/event-stream"
		}
		next++
		w.Header().Set("Content-Type", contentType)
		_, _ = w.Write(body)
	}))
	t.Cleanup(func() {
		server.Close()
		if next != len(files) {
			t.Errorf("%d of %d recorded responses used", next, len(files))
		}
	})
	return server
}
