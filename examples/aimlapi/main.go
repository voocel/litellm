package main

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/voocel/litellm"
	"github.com/voocel/litellm/examples/internal/exampleutil"
	"github.com/voocel/litellm/provider/aimlapi"
)

func main() {
	mode := "stream"
	if len(os.Args) > 1 {
		mode = os.Args[1]
	}

	provider, err := aimlapi.New(aimlapi.Config{
		APIKey:  os.Getenv("AIMLAPI_API_KEY"),
		BaseURL: os.Getenv("AIMLAPI_BASE_URL"),
	})
	if err != nil {
		log.Fatal(err)
	}
	client, err := litellm.New(provider)
	if err != nil {
		log.Fatal(err)
	}

	ctx := context.Background()
	switch mode {
	case "chat":
		runChat(ctx, client)
	case "stream":
		runStream(ctx, client)
	default:
		log.Fatalf("unknown mode %q; use one of: chat | stream", mode)
	}
}

func model() string {
	if m := os.Getenv("AIMLAPI_MODEL"); m != "" {
		return m
	}
	return "deepseek/deepseek-v4.1-flash"
}

func runChat(ctx context.Context, client *litellm.Client) {
	resp, err := client.Chat(ctx, litellm.Request{
		Model: model(),
		Messages: []litellm.Message{
			litellm.UserText("Explain model routers in one sentence."),
		},
		MaxTokens: new(256),
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(resp.Text())
}

func runStream(ctx context.Context, client *litellm.Client) {
	resp, err := exampleutil.Stream(ctx, client, litellm.Request{
		Model: model(),
		Messages: []litellm.Message{
			litellm.UserText("Explain model routers in one sentence."),
		},
		MaxTokens: new(256),
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println()
	fmt.Println()
	exampleutil.PrintUsage(resp.Usage)
}
