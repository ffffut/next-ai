package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

type response struct {
	Error   string  `json:"error"`
	Text    string  `json:"text"`
	Trained bool    `json:"trained"`
	Device  string  `json:"device"`
	Epochs  int     `json:"epochs"`
	Loss    float64 `json:"loss"`
}

func main() {
	if len(os.Args) < 2 {
		fail("usage: nextai <status|train|generate> [options]")
	}
	server := os.Getenv("NEXT_AI_SERVER")
	if server == "" {
		server = "http://127.0.0.1:8080"
	}

	switch os.Args[1] {
	case "status":
		result, err := request(http.MethodGet, server+"/api/status", nil)
		if err != nil {
			fail(err.Error())
		}
		fmt.Printf("trained: %t\n", result.Trained)
	case "train":
		flags := flag.NewFlagSet("train", flag.ExitOnError)
		file := flags.String("file", "", "text/code corpus file (defaults to stdin)")
		epochs := flags.Int("epochs", 5, "training epochs (1-50)")
		_ = flags.Parse(os.Args[2:])
		var data []byte
		var err error
		if *file != "" {
			data, err = os.ReadFile(*file)
		} else {
			data, err = io.ReadAll(os.Stdin)
		}
		if err != nil {
			fail(fmt.Sprintf("read corpus: %v", err))
		}
		result, err := request(http.MethodPost, server+"/api/train", map[string]any{
			"text": string(data), "epochs": *epochs,
		})
		if err != nil {
			fail(err.Error())
		}
		fmt.Printf("trained on %s; loss %.4f; epochs %d\n", result.Device, result.Loss, result.Epochs)
	case "generate":
		flags := flag.NewFlagSet("generate", flag.ExitOnError)
		prompt := flags.String("prompt", "", "starting text or code fragment")
		_ = flags.Parse(os.Args[2:])
		if strings.TrimSpace(*prompt) == "" {
			fail("provide a non-empty --prompt")
		}
		result, err := request(http.MethodPost, server+"/api/generate", map[string]any{"prompt": *prompt})
		if err != nil {
			fail(err.Error())
		}
		fmt.Println(result.Text)
	default:
		fail("unknown command: " + os.Args[1])
	}
}

func request(method, url string, payload any) (response, error) {
	var body io.Reader
	if payload != nil {
		encoded, err := json.Marshal(payload)
		if err != nil {
			return response{}, err
		}
		body = bytes.NewReader(encoded)
	}
	req, err := http.NewRequest(method, url, body)
	if err != nil {
		return response{}, err
	}
	if payload != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	client := &http.Client{Timeout: 30 * time.Minute}
	res, err := client.Do(req)
	if err != nil {
		return response{}, fmt.Errorf("connect to Next AI at %s: %w", url, err)
	}
	defer res.Body.Close()
	var result response
	if err := json.NewDecoder(res.Body).Decode(&result); err != nil {
		return response{}, fmt.Errorf("decode server response: %w", err)
	}
	if res.StatusCode < 200 || res.StatusCode >= 300 {
		if result.Error == "" {
			result.Error = res.Status
		}
		return response{}, fmt.Errorf("Next AI: %s", result.Error)
	}
	return result, nil
}

func fail(message string) {
	fmt.Fprintln(os.Stderr, message)
	os.Exit(1)
}
