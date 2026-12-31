// Command server answers prediction requests for one plainml model, without Python.
//
// It serves the same GET /, GET /health and POST /predict as `plainml serve`. Set
// PLAINML_API_KEY to require an X-API-Key header.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	maxRows  = 100_000
	maxBytes = 200 << 20
	// how much of a request to read before turning it away
	maxUnread = 1 << 20
	// how far an answer may be from Python's. XGBoost adds up in 32 bits, so some difference is normal
	tolerance = 1e-5
)

func main() {
	log.SetFlags(0)
	addr := flag.String("addr", "127.0.0.1:8000", "address to listen on")
	check := flag.Bool("check", false, "check the model against Python's answers, then exit")
	health := flag.Bool("health", false, "ask a running server if it's healthy, then exit")
	flag.Parse()
	if *health {
		_, port, _ := strings.Cut(*addr, ":")
		client := http.Client{Timeout: 4 * time.Second}
		response, err := client.Get("http://127.0.0.1:" + port + "/health")
		if err != nil || response.StatusCode != http.StatusOK {
			os.Exit(1)
		}
		return
	}
	path := flag.Arg(0)
	if path == "" {
		path = "model.plainml"
	}
	m, err := loadModel(path)
	if err != nil {
		log.Fatal(err)
	}
	if err := m.selfCheck(); err != nil {
		log.Fatalf("Not starting: %v", err)
	}
	log.Printf("Checked: %d made-up rows match Python's answers.", len(m.Check.Rows))
	if *check {
		return
	}

	key := os.Getenv("PLAINML_API_KEY")
	server := &http.Server{Addr: *addr, Handler: m.handler(key), ReadHeaderTimeout: 10 * time.Second}
	stop, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	go func() {
		<-stop.Done()
		finish, cancel := context.WithTimeout(context.Background(), 8*time.Second)
		defer cancel()
		_ = server.Shutdown(finish)
	}()
	log.Printf("Serving on http://%s", *addr)
	if key == "" && !strings.HasPrefix(*addr, "127.0.0.1:") {
		log.Print("No API key set: anyone who can reach this address can use it. Set PLAINML_API_KEY to require one.")
	}
	if err := server.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		log.Fatal(err)
	}
}

// --- predicting ---

type voter interface{ vote(x []float64) int }

// predict gives a row's probabilities and its class, or for an amount just the one value.
func (m *model) predict(row map[string]any) ([]float64, int, error) {
	in := input{prepared: make([][]float64, len(m.Prep))}
	for i, p := range m.Prep {
		x, err := p.transform(row)
		if err != nil {
			return nil, 0, err
		}
		in.prepared[i] = x
	}
	values := m.run.eval(in)
	if m.Task != "classification" {
		return values, 0, nil
	}
	if m.Threshold != nil {
		if values[1] >= *m.Threshold {
			return values, 1, nil
		}
		return values, 0, nil
	}
	if p, ok := m.run.(*pipeline); ok {
		if v, ok := p.model.(voter); ok {
			return values, v.vote(in.prepared[p.prep]), nil
		}
	}
	return values, largest(values), nil
}

// selfCheck predicts the rows stored in the model file and compares with what Python said.
func (m *model) selfCheck() error {
	if len(m.Check.Rows) == 0 || len(m.Check.Values) != len(m.Check.Rows) {
		return errors.New("the model file has no rows to check it with")
	}
	for i, row := range m.Check.Rows {
		var expected []float64
		if m.Task == "classification" {
			if err := json.Unmarshal(m.Check.Values[i], &expected); err != nil {
				return err
			}
		} else {
			expected = make([]float64, 1)
			if err := json.Unmarshal(m.Check.Values[i], &expected[0]); err != nil {
				return err
			}
		}
		values, answer, err := m.predict(row)
		if err != nil {
			return fmt.Errorf("row %d of the check: %w", i, err)
		}
		if len(values) != len(expected) {
			return fmt.Errorf("row %d of the check: %d values instead of %d", i, len(values), len(expected))
		}
		for k, v := range values {
			// written this way round so that NaN fails
			if !(math.Abs(v-expected[k]) <= tolerance*math.Max(1, math.Abs(expected[k]))) {
				return fmt.Errorf("on row %d of the check it gives %v where Python gave %v", i, v, expected[k])
			}
		}
		if m.Task == "classification" && answer != m.Check.Answers[i] &&
			math.Abs(values[answer]-values[m.Check.Answers[i]]) > tolerance {
			return fmt.Errorf("on row %d of the check it answers %s where Python answered %s",
				i, m.ClassNames[answer], m.ClassNames[m.Check.Answers[i]])
		}
	}
	return nil
}

// predictions writes the answer to every row as JSON, sharing the work between the cores.
func (m *model) predictions(rows []map[string]any) ([][]byte, error) {
	out, failures := make([][]byte, len(rows)), make([]error, len(rows))
	workers := min(runtime.GOMAXPROCS(0), len(rows))
	var group sync.WaitGroup
	for w := 0; w < workers; w++ {
		group.Add(1)
		go func() {
			defer group.Done()
			for i := w; i < len(rows); i += workers {
				values, answer, err := m.predict(rows[i])
				if err != nil {
					failures[i] = err
					return
				}
				out[i] = m.answer(values, answer)
			}
		}()
	}
	group.Wait()
	for i, err := range failures {
		if err != nil {
			return nil, fmt.Errorf("Row %d, %w", i+1, err)
		}
	}
	return out, nil
}

func (m *model) answer(values []float64, class int) []byte {
	var b bytes.Buffer
	b.WriteByte('{')
	b.Write(quote("predicted_" + m.Target))
	b.WriteByte(':')
	if m.Task != "classification" {
		if math.IsNaN(values[0]) || math.IsInf(values[0], 0) {
			b.WriteString("null") // far outside what the model knows, as in plainml serve
		} else {
			b.Write(quote(values[0]))
		}
	} else {
		b.Write(m.Classes[class])
		b.WriteString(`,"confidence":`)
		b.Write(quote(round4(values[class])))
		for i, name := range m.ClassNames {
			b.WriteByte(',')
			b.Write(quote("probability_" + name))
			b.WriteByte(':')
			b.Write(quote(round4(values[i])))
		}
	}
	b.WriteByte('}')
	return b.Bytes()
}

func round4(v float64) float64 { return math.RoundToEven(v*1e4) / 1e4 }

func quote(v any) []byte {
	var b bytes.Buffer
	encoder := json.NewEncoder(&b)
	encoder.SetEscapeHTML(false)
	_ = encoder.Encode(v) // strings, numbers and maps of them: can't fail
	return bytes.TrimSpace(b.Bytes())
}

// --- the API ---

func (m *model) handler(key string) http.Handler {
	routes := http.NewServeMux()
	routes.HandleFunc("GET /{$}", func(w http.ResponseWriter, _ *http.Request) {
		reply(w, http.StatusOK, m.Describe)
	})
	routes.HandleFunc("POST /predict", m.handlePredict)
	guarded := guard(key, routes)
	public := http.NewServeMux()
	public.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		reply(w, http.StatusOK, []byte(`{"status":"ok"}`))
	})
	public.Handle("/", guarded)
	return public
}

func guard(key string, next http.Handler) http.Handler {
	want := sha256.Sum256([]byte(key))
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got := sha256.Sum256([]byte(r.Header.Get("X-API-Key")))
		if key != "" && subtle.ConstantTimeCompare(got[:], want[:]) != 1 {
			// closing with the request half read makes Windows drop the answer too
			_ = http.NewResponseController(w).SetReadDeadline(time.Now().Add(5 * time.Second))
			_, _ = io.CopyN(io.Discard, r.Body, maxUnread)
			refuse(w, http.StatusUnauthorized, "Missing or wrong API key: send the X-API-Key header.")
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (m *model) handlePredict(w http.ResponseWriter, r *http.Request) {
	rows, err := readRows(http.MaxBytesReader(w, r.Body, maxBytes))
	var tooBig *http.MaxBytesError
	switch {
	case errors.As(err, &tooBig):
		refuse(w, http.StatusRequestEntityTooLarge, "Send at most 200 MB per request.")
		return
	case err != nil:
		refuse(w, http.StatusUnprocessableEntity, err.Error())
		return
	case len(rows) > maxRows:
		refuse(w, http.StatusRequestEntityTooLarge, "Send at most 100,000 rows per request.")
		return
	}
	absent := []string{}
	for _, name := range m.Features {
		found := false
		for _, row := range rows {
			if _, found = row[name]; found {
				break
			}
		}
		if !found {
			absent = append(absent, name)
		}
	}
	sort.Strings(absent)
	if len(m.Features) > 0 && len(absent) == len(m.Features) {
		refuse(w, http.StatusUnprocessableEntity, fmt.Sprintf(
			"None of the model's columns were sent. Expected some of: %s",
			strings.Join(absent[:min(20, len(absent))], ", ")))
		return
	}
	answers, err := m.predictions(rows)
	if err != nil {
		refuse(w, http.StatusUnprocessableEntity, err.Error())
		return
	}
	var described struct {
		Model json.RawMessage `json:"model"`
	}
	_ = json.Unmarshal(m.Describe, &described)
	var b bytes.Buffer
	b.WriteString(`{"predictions":[`)
	b.Write(bytes.Join(answers, []byte(",")))
	b.WriteString(`],"model":`)
	b.Write(described.Model)
	b.WriteString(`,"missing_columns":`)
	b.Write(quote(absent))
	b.WriteByte('}')
	reply(w, http.StatusOK, b.Bytes())
}

var errShape = errors.New(`Send {"rows": [{"column": value, ...}, ...]}`)

// readRows accepts {"rows": [...]}, a list of rows, or a single row.
func readRows(body io.Reader) ([]map[string]any, error) {
	decoder := json.NewDecoder(body)
	decoder.UseNumber()
	var payload any
	if err := decoder.Decode(&payload); err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			return nil, err
		}
		return nil, errors.New("The request isn't valid JSON.")
	}
	if _, err := decoder.Token(); err != io.EOF {
		return nil, errors.New("The request isn't valid JSON.")
	}
	if object, ok := payload.(map[string]any); ok {
		if inner, ok := object["rows"]; ok {
			payload = inner
		}
	}
	if object, ok := payload.(map[string]any); ok {
		payload = []any{object}
	}
	list, ok := payload.([]any)
	if !ok || len(list) == 0 {
		return nil, errShape
	}
	rows := make([]map[string]any, len(list))
	for i, item := range list {
		if rows[i], ok = item.(map[string]any); !ok {
			return nil, errShape
		}
	}
	return rows, nil
}

func reply(w http.ResponseWriter, status int, body []byte) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_, _ = w.Write(body)
}

func refuse(w http.ResponseWriter, status int, detail string) {
	reply(w, status, quote(map[string]string{"detail": detail}))
}
