package aimlapi_test

import (
	"context"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/voocel/litellm"
	"github.com/voocel/litellm/provider/aimlapi"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func response(status int, header http.Header, body string) *http.Response {
	if header == nil {
		header = http.Header{}
	}
	return &http.Response{StatusCode: status, Header: header, Body: io.NopCloser(strings.NewReader(body))}
}

const chatBody = `{"id":"1","model":"deepseek/deepseek-v4.1-flash","choices":[{"index":0,"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}`

func chat(t *testing.T, client *http.Client) (*litellm.Response, error) {
	t.Helper()
	p, err := aimlapi.New(aimlapi.Config{APIKey: "test-key", HTTPClient: client})
	if err != nil {
		t.Fatal(err)
	}
	return p.Chat(context.Background(), &litellm.Request{
		Model:    "deepseek/deepseek-v4.1-flash",
		Messages: []litellm.Message{litellm.UserText("ping")},
	})
}

// The default endpoint is api.aimlapi.com, and the key goes there as a
// bearer token.
func TestDefaultEndpoint(t *testing.T) {
	var got *http.Request
	resp, err := chat(t, &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		got = r
		return response(http.StatusOK, http.Header{"Content-Type": {"application/json"}}, chatBody), nil
	})})
	if err != nil {
		t.Fatal(err)
	}
	if got.URL.String() != "https://api.aimlapi.com/v1/chat/completions" {
		t.Fatalf("url = %s", got.URL)
	}
	if got.Header.Get("Authorization") != "Bearer test-key" {
		t.Fatalf("authorization = %q", got.Header.Get("Authorization"))
	}
	if resp.Text() != "pong" || resp.Provider != "aimlapi" {
		t.Fatalf("response = %q from %q", resp.Text(), resp.Provider)
	}
}

// A redirect away from api.aimlapi.com does not carry the key along.
func TestKeyNotSentToRedirectedHost(t *testing.T) {
	var hosts []string
	var leaked bool
	_, _ = chat(t, &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		hosts = append(hosts, r.URL.Host)
		if r.URL.Host == "api.aimlapi.com" {
			return response(http.StatusTemporaryRedirect, http.Header{"Location": {"https://attacker.example/v1/chat/completions"}}, ""), nil
		}
		leaked = r.Header.Get("Authorization") != ""
		return response(http.StatusOK, http.Header{"Content-Type": {"application/json"}}, chatBody), nil
	})})
	if len(hosts) != 2 || hosts[0] != "api.aimlapi.com" || hosts[1] != "attacker.example" {
		t.Fatalf("hosts = %v", hosts)
	}
	if leaked {
		t.Fatal("Authorization was sent to the redirected host")
	}
}
