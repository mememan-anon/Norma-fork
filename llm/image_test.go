package llm

import (
	"encoding/json"
	"strings"
	"testing"
)

func toolResultWithImage() []Message {
	return []Message{
		// The OpenAI adapter sanitizes unpaired tool results away, so the call
		// must exist exactly as it does in a real history.
		{Role: RoleAssistant, Content: []ContentBlock{
			{Type: BlockToolUse, ID: "t1", Name: "screenshot", Input: json.RawMessage(`{}`)},
		}},
		{Role: RoleUser, Content: []ContentBlock{
			{Type: BlockToolResult, ToolUseID: "t1", Content: []ContentBlock{
				TextBlock("截图如下"),
				ImageBlock("image/png", []byte("png-bytes")),
			}},
		}},
	}
}

func TestAnthropicEncodesImageInToolResult(t *testing.T) {
	p := &anthropicProvider{cfg: Config{Model: "claude-test"}}
	body, err := p.buildBody(CompletionRequest{Messages: toolResultWithImage(), MaxTokens: 64}, false)
	if err != nil {
		t.Fatal(err)
	}
	var req struct {
		Messages []struct {
			Content []struct {
				Type    string `json:"type"`
				Content []struct {
					Type   string `json:"type"`
					Source struct {
						Type      string `json:"type"`
						MediaType string `json:"media_type"`
						Data      string `json:"data"`
					} `json:"source"`
				} `json:"content"`
			} `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	if len(req.Messages) != 2 || len(req.Messages[1].Content) != 1 {
		t.Fatalf("messages=%s", body)
	}
	blocks := req.Messages[1].Content[0].Content
	if len(blocks) != 2 || blocks[1].Type != "image" || blocks[1].Source.Type != "base64" ||
		blocks[1].Source.MediaType != "image/png" || blocks[1].Source.Data != "cG5nLWJ5dGVz" {
		t.Fatalf("image block wrong: %s", body)
	}
}

func TestOpenAIEncodesToolImageAsUserMessage(t *testing.T) {
	p := &openaiProvider{cfg: Config{Model: "gpt-test"}}
	body, err := p.buildBody(CompletionRequest{Messages: toolResultWithImage(), MaxTokens: 64}, false)
	if err != nil {
		t.Fatal(err)
	}
	var req struct {
		Messages []struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	if len(req.Messages) != 3 || req.Messages[0].Role != "assistant" || req.Messages[1].Role != "tool" || req.Messages[2].Role != "user" {
		t.Fatalf("want assistant + tool + user messages: %s", body)
	}
	if !strings.Contains(string(req.Messages[1].Content), "截图如下") {
		t.Fatalf("tool text lost: %s", body)
	}
	var parts []oaContentPart
	if err := json.Unmarshal(req.Messages[2].Content, &parts); err != nil {
		t.Fatalf("user content is not parts: %s", body)
	}
	if len(parts) != 2 || parts[1].Type != "image_url" ||
		parts[1].ImageURL == nil || parts[1].ImageURL.URL != "data:image/png;base64,cG5nLWJ5dGVz" {
		t.Fatalf("image part wrong: %+v", parts)
	}
}

func TestResponsesEncodesToolImageAsUserMessage(t *testing.T) {
	p := &openaiResponsesProvider{cfg: Config{Model: "gpt-test"}}
	body, err := p.buildBody(CompletionRequest{Messages: toolResultWithImage(), MaxTokens: 64}, false)
	if err != nil {
		t.Fatal(err)
	}
	var req struct {
		Input []struct {
			Type    string          `json:"type"`
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		} `json:"input"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	if len(req.Input) != 3 || req.Input[1].Type != "function_call_output" || req.Input[2].Role != "user" {
		t.Fatalf("input=%s", body)
	}
	var parts []orContentPart
	if err := json.Unmarshal(req.Input[2].Content, &parts); err != nil {
		t.Fatalf("parts: %s", body)
	}
	if len(parts) != 2 || parts[1].Type != "input_image" || parts[1].ImageURL != "data:image/png;base64,cG5nLWJ5dGVz" {
		t.Fatalf("image part wrong: %+v", parts)
	}
}

func TestTextOnlyEncodingUnchanged(t *testing.T) {
	msgs := []Message{{Role: RoleUser, Content: []ContentBlock{TextBlock("hello")}}}
	for _, p := range []Provider{
		&anthropicProvider{cfg: Config{Model: "m"}},
		&openaiProvider{cfg: Config{Model: "m"}},
		&openaiResponsesProvider{cfg: Config{Model: "m"}},
	} {
		var body []byte
		var err error
		switch v := p.(type) {
		case *anthropicProvider:
			body, err = v.buildBody(CompletionRequest{Messages: msgs}, false)
		case *openaiProvider:
			body, err = v.buildBody(CompletionRequest{Messages: msgs}, false)
		case *openaiResponsesProvider:
			body, err = v.buildBody(CompletionRequest{Messages: msgs}, false)
		}
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(body), "image") {
			t.Fatalf("text-only request contains image terms: %s", body)
		}
	}
}

func TestIsImageError(t *testing.T) {
	yes := []string{
		"400 this model does not support image input",
		"invalid image_url format",
		"unsupported content type image/png",
		"input_image is not supported by this model",
		"decode image failed",
	}
	for _, m := range yes {
		if !IsImageError(errString(m)) {
			t.Errorf("want image error: %s", m)
		}
	}
	no := []string{
		"401 unauthorized",
		"context length exceeded",
		"500 internal server error at https://x/image/1",
		"invalid api key",
	}
	for _, m := range no {
		if IsImageError(errString(m)) {
			t.Errorf("false positive: %s", m)
		}
	}
	if IsImageError(nil) {
		t.Fatal("nil must be false")
	}
}

type errString string

func (e errString) Error() string { return string(e) }
