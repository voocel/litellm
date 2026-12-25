// Package aimlapi connects to the AI/ML API, an OpenAI-compatible gateway to
// models of many vendors.
package aimlapi

import (
	"github.com/voocel/litellm/provider/compat"
	"github.com/voocel/litellm/provider/internal/openaicompat"
)

// Config and Provider are shared with package compat.
type (
	Config   = compat.Config
	Provider = compat.Provider
)

// New connects to https://api.aimlapi.com/v1. Models are named
// "<vendor>/<model>", such as "deepseek/deepseek-v4.1-flash". Thinking maps
// Effort to reasoning_effort and Disabled to reasoning_effort "none";
// BudgetTokens is rejected. Cache breakpoints are dropped.
func New(cfg Config) (*Provider, error) {
	return openaicompat.New(cfg, openaicompat.Spec{
		Name:            "aimlapi",
		BaseURL:         "https://api.aimlapi.com/v1",
		APIKeyRequired:  true,
		ReasoningFields: []string{"reasoning_content", "reasoning"},
	})
}
