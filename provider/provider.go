// Package provider builds the built-in providers by name, for applications
// that choose a provider from configuration. Its subpackages, such as
// provider/openai, are the providers themselves; settings beyond Config are
// set by building a provider from its own package.
package provider

import (
	"context"
	"fmt"
	"maps"
	"slices"

	"github.com/voocel/litellm"
	"github.com/voocel/litellm/gateway"
	"github.com/voocel/litellm/provider/aimlapi"
	"github.com/voocel/litellm/provider/anthropic"
	"github.com/voocel/litellm/provider/bedrock"
	"github.com/voocel/litellm/provider/compat"
	"github.com/voocel/litellm/provider/deepseek"
	"github.com/voocel/litellm/provider/gemini"
	"github.com/voocel/litellm/provider/glm"
	"github.com/voocel/litellm/provider/grok"
	"github.com/voocel/litellm/provider/mimo"
	"github.com/voocel/litellm/provider/minimax"
	"github.com/voocel/litellm/provider/ollama"
	"github.com/voocel/litellm/provider/openai"
	"github.com/voocel/litellm/provider/openrouter"
	"github.com/voocel/litellm/provider/qwen"
)

// Config holds the connection settings the providers share, plus the few
// that belong to one provider. Bedrock signs requests with Region and
// Credentials instead of an API key, headers or user agent.
type Config struct {
	// Name identifies the provider in responses, errors and ProviderState;
	// empty uses the provider's own name. Give each endpoint of one protocol
	// its own name, so replay state reaches only the endpoint that issued it.
	Name string
	// APIKey authenticates requests; APIKeyFunc, when set, resolves it per
	// request instead.
	APIKey     string
	APIKeyFunc func(context.Context) (string, error)
	// BaseURL overrides the provider's endpoint; compat and gateway require
	// it, gateway as the URL its Server is served at.
	BaseURL string
	// HTTPClient sends requests; nil uses http.DefaultClient. Wrap it with
	// retry.NewHTTPClient to retry.
	HTTPClient litellm.HTTPClient
	UserAgent  string
	// Headers are set after the defaults, so they can override them.
	Headers map[string]string

	// API selects the openai endpoint: openai.APIChat (the default) or
	// openai.APIResponses.
	API string
	// AllowUnknownProviderOptions makes the Chat Completions vendors
	// (aimlapi, deepseek, glm, grok, mimo, minimax, ollama, openrouter, qwen) copy
	// options they do not list into the request body, as compat always does.
	AllowUnknownProviderOptions bool
	// Region and Credentials configure bedrock.
	Region      string
	Credentials bedrock.CredentialsProvider
}

// New returns the provider called name, one of Names.
func New(name string, cfg Config) (litellm.Provider, error) {
	build, ok := builders[name]
	if !ok {
		return nil, litellm.NewError("", litellm.ErrorTypeValidation, fmt.Sprintf("unknown provider %q", name), nil)
	}
	return build(cfg)
}

// CatalogName returns the name LiteLLM's model list, which package catalog
// loads, files model under when the provider called name serves it: OpenAI,
// Anthropic and Bedrock models are unprefixed, others take the list's prefix
// for the vendor, such as "xai/" for grok. It reports false for aimlapi,
// compat, gateway and unknown names, whose list prefix is not known.
func CatalogName(name, model string) (string, bool) {
	prefix, ok := catalogPrefixes[name]
	return prefix + model, ok
}

var catalogPrefixes = map[string]string{
	"anthropic": "", "bedrock": "", "openai": "",
	"deepseek": "deepseek/", "gemini": "gemini/", "glm": "zai/", "grok": "xai/",
	"mimo": "xiaomi_mimo/", "minimax": "minimax/", "ollama": "ollama/",
	"openrouter": "openrouter/", "qwen": "dashscope/",
}

// Names returns the provider names New accepts, sorted.
func Names() []string {
	return slices.Sorted(maps.Keys(builders))
}

var builders = map[string]func(Config) (litellm.Provider, error){
	"aimlapi": chatCompletions(aimlapi.New),
	"anthropic": func(c Config) (litellm.Provider, error) {
		return asProvider(anthropic.New(anthropic.Config{
			Name: c.Name, APIKey: c.APIKey, APIKeyFunc: c.APIKeyFunc, BaseURL: c.BaseURL,
			HTTPClient: c.HTTPClient, UserAgent: c.UserAgent, Headers: c.Headers,
		}))
	},
	"bedrock": func(c Config) (litellm.Provider, error) {
		return asProvider(bedrock.New(bedrock.Config{
			Name: c.Name, Region: c.Region, BaseURL: c.BaseURL, Credentials: c.Credentials, HTTPClient: c.HTTPClient,
		}))
	},
	"compat":   chatCompletions(compat.New),
	"deepseek": chatCompletions(deepseek.New),
	"gemini": func(c Config) (litellm.Provider, error) {
		return asProvider(gemini.New(gemini.Config{
			Name: c.Name, APIKey: c.APIKey, APIKeyFunc: c.APIKeyFunc, BaseURL: c.BaseURL,
			HTTPClient: c.HTTPClient, UserAgent: c.UserAgent, Headers: c.Headers,
		}))
	},
	"gateway": func(c Config) (litellm.Provider, error) {
		return asProvider(gateway.New(gateway.Config{
			Name: c.Name, BaseURL: c.BaseURL, APIKey: c.APIKey, APIKeyFunc: c.APIKeyFunc,
			HTTPClient: c.HTTPClient, UserAgent: c.UserAgent, Headers: c.Headers,
		}))
	},
	"glm":     chatCompletions(glm.New),
	"grok":    chatCompletions(grok.New),
	"mimo":    chatCompletions(mimo.New),
	"minimax": chatCompletions(minimax.New),
	"ollama":  chatCompletions(ollama.New),
	"openai": func(c Config) (litellm.Provider, error) {
		return asProvider(openai.New(openai.Config{
			Name: c.Name, API: c.API, APIKey: c.APIKey, APIKeyFunc: c.APIKeyFunc, BaseURL: c.BaseURL,
			HTTPClient: c.HTTPClient, UserAgent: c.UserAgent, Headers: c.Headers,
		}))
	},
	"openrouter": chatCompletions(openrouter.New),
	"qwen":       chatCompletions(qwen.New),
}

// chatCompletions builds a Chat Completions vendor; they share compat.Config.
func chatCompletions[P litellm.Provider](build func(compat.Config) (P, error)) func(Config) (litellm.Provider, error) {
	return func(c Config) (litellm.Provider, error) {
		return asProvider(build(compat.Config{
			Name: c.Name, APIKey: c.APIKey, APIKeyFunc: c.APIKeyFunc, BaseURL: c.BaseURL,
			HTTPClient: c.HTTPClient, UserAgent: c.UserAgent, Headers: c.Headers,
			AllowUnknownProviderOptions: c.AllowUnknownProviderOptions,
		}))
	}
}

// asProvider returns a failed build as a nil Provider, not a typed nil.
func asProvider[P litellm.Provider](p P, err error) (litellm.Provider, error) {
	if err != nil {
		return nil, err
	}
	return p, nil
}
