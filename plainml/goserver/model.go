package main

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

// The model file is written by plainml/portable.py, which describes its layout.

const magic = "PLAINML1"

type model struct {
	Task       string            `json:"task"`
	Target     string            `json:"target"`
	Features   []string          `json:"features"`
	Classes    []json.RawMessage `json:"classes"`
	ClassNames []string          `json:"class_names"`
	Threshold  *float64          `json:"threshold"`
	Describe   json.RawMessage   `json:"describe"`
	Prep       []*prep           `json:"prep"`
	Root       json.RawMessage   `json:"model"`
	Check      struct {
		Rows    []map[string]any  `json:"rows"`
		Values  []json.RawMessage `json:"values"`
		Answers []int             `json:"answers"`
	} `json:"check"`
	run node
}

// input is one row on its way through the model: every way it was prepared, and the one in use.
type input struct {
	prepared [][]float64
	x        []float64
}

// node is one step of a model. A classifier's last step gives a probability per class.
type node interface {
	eval(in input) []float64
}

func loadModel(path string) (*model, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	unzipped, err := gzip.NewReader(bufio.NewReader(file))
	if err != nil {
		return nil, fmt.Errorf("%s isn't a plainml model file: %w", path, err)
	}
	start := make([]byte, len(magic)+8)
	if _, err := io.ReadFull(unzipped, start); err != nil || string(start[:len(magic)]) != magic {
		return nil, fmt.Errorf("%s isn't a plainml model file this server can read", path)
	}
	rest, err := io.ReadAll(unzipped)
	if err != nil {
		return nil, err
	}
	size := binary.LittleEndian.Uint64(start[len(magic):])
	if size > uint64(len(rest)) {
		return nil, fmt.Errorf("%s is cut short", path)
	}
	m := &model{}
	header := json.NewDecoder(bytes.NewReader(rest[:size]))
	header.UseNumber()
	if err := header.Decode(m); err != nil {
		return nil, err
	}
	m.run, err = build(m.Root, rest[size:])
	m.Root = nil
	return m, err
}

// array points at numbers stored after the header.
type array struct {
	Dtype string `json:"dtype"`
	At    int    `json:"at"`
	N     int    `json:"n"`
}

func (a array) bytes(data []byte, width int) ([]byte, error) {
	if a.At < 0 || a.N < 0 || a.N > len(data)/width || a.At > len(data)-a.N*width {
		return nil, fmt.Errorf("the model file is cut short")
	}
	return data[a.At : a.At+a.N*width], nil
}

func (a array) floats(data []byte) ([]float64, error) {
	width := 8
	if a.Dtype == "f4" {
		width = 4
	}
	raw, err := a.bytes(data, width)
	if err != nil {
		return nil, err
	}
	out := make([]float64, a.N)
	for i := range out {
		if width == 4 {
			out[i] = float64(math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:])))
		} else {
			out[i] = math.Float64frombits(binary.LittleEndian.Uint64(raw[8*i:]))
		}
	}
	return out, nil
}

func (a array) ints(data []byte) ([]int32, error) {
	raw, err := a.bytes(data, 4)
	if err != nil {
		return nil, err
	}
	out := make([]int32, a.N)
	for i := range out {
		out[i] = int32(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	return out, nil
}

// stored has every field a step can have; each kind uses a few.
type stored struct {
	Kind      string            `json:"kind"`
	Prep      int               `json:"prep"`
	Model     json.RawMessage   `json:"model"`
	Models    []json.RawMessage `json:"models"`
	Final     json.RawMessage   `json:"final"`
	Weights   []float64         `json:"weights"`
	Link      string            `json:"link"`
	Bias      []float64         `json:"bias"`
	Outputs   int               `json:"outputs"`
	Roots     []int32           `json:"roots"`
	Group     []int             `json:"group"`
	Width     int               `json:"width"`
	Mean      json.RawMessage   `json:"mean"` // true for a forest, an array for "gaussian"
	Float32   bool              `json:"float32"`
	Strict    bool              `json:"strict"`
	Feature   array             `json:"feature"`
	Threshold array             `json:"threshold"`
	Left      array             `json:"left"`
	Right     array             `json:"right"`
	Leaf      array             `json:"leaf"`
	Depth     []int             `json:"depth"`
	Scale     float64           `json:"scale"`
	Coef      array             `json:"coef"`
	Variance  array             `json:"variance"`
	Vectors   array             `json:"vectors"`
	Gamma     float64           `json:"gamma"`
	Inputs    int               `json:"inputs"`
	Counts    []int             `json:"counts"`
	ProbA     []float64         `json:"prob_a"`
	ProbB     []float64         `json:"prob_b"`
	Curves    []curve           `json:"curves"`
	Odds      float64           `json:"odds"`
	Layers    []struct {
		Inputs  int       `json:"inputs"`
		Weights array     `json:"weights"`
		Bias    []float64 `json:"bias"`
	} `json:"layers"`
}

func build(raw json.RawMessage, data []byte) (node, error) {
	var s stored
	if err := json.Unmarshal(raw, &s); err != nil {
		return nil, err
	}
	var failed error
	floats := func(a array) []float64 {
		out, err := a.floats(data)
		if err != nil {
			failed = err
		}
		return out
	}
	ints := func(a array) []int32 {
		out, err := a.ints(data)
		if err != nil {
			failed = err
		}
		return out
	}
	child := func(raw json.RawMessage) node {
		out, err := build(raw, data)
		if err != nil {
			failed = err
		}
		return out
	}
	children := func() []node {
		out := make([]node, len(s.Models))
		for i, raw := range s.Models {
			out[i] = child(raw)
		}
		return out
	}
	var n node
	switch s.Kind {
	case "constant":
		n = constant(s.Bias)
	case "pipeline":
		n = &pipeline{s.Prep, child(s.Model)}
	case "expm1":
		n = &expm1{child(s.Model)}
	case "mean":
		n = &weightedMean{children(), s.Weights}
	case "stack":
		n = &stack{children(), child(s.Final)}
	case "calibrated":
		n = &calibrated{child(s.Model), s.Curves, s.Odds}
	case "linear":
		n = &linear{floats(s.Coef), s.Bias, s.Link}
	case "trees":
		group := s.Group
		if group == nil && s.Width == 1 {
			group = make([]int, len(s.Roots))
			for i := range group {
				group[i] = i % s.Outputs
			}
		}
		n = &trees{
			roots: s.Roots, group: group, feature: ints(s.Feature), threshold: floats(s.Threshold),
			left: ints(s.Left), right: ints(s.Right), leaf: floats(s.Leaf), width: s.Width,
			outputs: s.Outputs, bias: s.Bias, mean: string(s.Mean) == "true",
			float32: s.Float32, strict: s.Strict, link: s.Link,
		}
	case "even_trees":
		n = &evenTrees{s.Depth, ints(s.Feature), floats(s.Threshold), floats(s.Leaf), s.Scale, s.Bias, s.Link}
	case "network":
		net := &network{link: s.Link}
		for _, l := range s.Layers {
			net.layers = append(net.layers, layer{l.Inputs, floats(l.Weights), l.Bias})
		}
		n = net
	case "gaussian":
		var mean array
		if err := json.Unmarshal(s.Mean, &mean); err != nil {
			return nil, err
		}
		n = &gaussian{floats(mean), floats(s.Variance), s.Bias}
	case "svm":
		n = &svm{s.Gamma, floats(s.Vectors), s.Inputs, floats(s.Coef), s.Bias, s.Counts, s.ProbA, s.ProbB}
	default:
		return nil, fmt.Errorf("this server is too old for the model: it has a '%s' step", s.Kind)
	}
	return n, failed
}

// finish turns raw scores into the answer: probabilities, or an amount.
func finish(link string, scores []float64) []float64 {
	switch link {
	case "sigmoid":
		p := sigmoid(scores[0])
		return []float64{1 - p, p}
	case "softmax":
		most := math.Inf(-1)
		for _, s := range scores {
			most = math.Max(most, s)
		}
		for i, s := range scores {
			scores[i] = math.Exp(s - most)
		}
		return shares(scores)
	case "ovr": // one yes-or-no model per class
		for i, s := range scores {
			scores[i] = sigmoid(s)
		}
		return shares(scores)
	case "exp":
		scores[0] = math.Exp(scores[0])
	}
	return scores
}

func sigmoid(v float64) float64 { return 1 / (1 + math.Exp(-v)) }

func shares(values []float64) []float64 {
	total := 0.0
	for _, v := range values {
		total += v
	}
	for i := range values {
		if total > 0 {
			values[i] /= total
		} else {
			values[i] = 1 / float64(len(values))
		}
	}
	return values
}

// float64() around a product stops the compiler fusing it with the addition, which some
// processors do and others don't: every computer should give the same answer.
func dot(a, b []float64) float64 {
	total := 0.0
	for i, v := range a {
		total += float64(v * b[i])
	}
	return total
}

// --- combining models ---

type constant []float64

func (c constant) eval(input) []float64 { return append([]float64(nil), c...) }

type pipeline struct {
	prep  int
	model node
}

func (p *pipeline) eval(in input) []float64 {
	in.x = in.prepared[p.prep]
	return p.model.eval(in)
}

type expm1 struct{ model node }

func (e *expm1) eval(in input) []float64 {
	out := e.model.eval(in)
	out[0] = math.Expm1(out[0])
	return out
}

type weightedMean struct {
	models  []node
	weights []float64
}

func (m *weightedMean) eval(in input) []float64 {
	var out []float64
	total := 0.0
	for i, member := range m.models {
		values := member.eval(in)
		if out == nil {
			out = make([]float64, len(values))
		}
		for j, v := range values {
			out[j] += float64(m.weights[i] * v)
		}
		total += m.weights[i]
	}
	for j := range out {
		out[j] /= total
	}
	return out
}

type stack struct {
	models []node
	final  node
}

func (s *stack) eval(in input) []float64 {
	var x []float64
	for _, member := range s.models {
		values := member.eval(in)
		if len(values) == 2 { // two classes: the second probability says it all
			values = values[1:]
		}
		x = append(x, values...)
	}
	return s.final.eval(input{x: x})
}

// curve maps a score to a probability: a sigmoid, or straight lines between points.
type curve struct {
	A float64   `json:"a"`
	B float64   `json:"b"`
	X []float64 `json:"x"`
	Y []float64 `json:"y"`
}

func (c *curve) at(v float64) float64 {
	if c.X == nil {
		return sigmoid(-(float64(c.A*v) + c.B))
	}
	last := len(c.X) - 1
	if v <= c.X[0] {
		return c.Y[0]
	}
	if v >= c.X[last] {
		return c.Y[last]
	}
	i := 0
	for c.X[i+1] <= v {
		i++
	}
	slope := (c.Y[i+1] - c.Y[i]) / (c.X[i+1] - c.X[i])
	return float64(slope*(v-c.X[i])) + c.Y[i]
}

type calibrated struct {
	model  node
	curves []curve
	odds   float64 // when set, the curves take log-odds, of probabilities kept this far from 0 and 1
}

func (c *calibrated) eval(in input) []float64 {
	scores := c.model.eval(in)
	if c.odds > 0 {
		for i, p := range scores {
			p = math.Min(math.Max(p, c.odds), 1-c.odds)
			scores[i] = math.Log(p / (1 - p))
		}
	}
	if len(c.curves) == 1 {
		p := c.curves[0].at(scores[len(scores)-1])
		return []float64{1 - p, p}
	}
	for i := range scores {
		scores[i] = c.curves[i].at(scores[i])
	}
	return shares(scores)
}

// --- single models ---

type linear struct {
	coef []float64 // one row per output
	bias []float64
	link string
}

func (l *linear) eval(in input) []float64 {
	out := make([]float64, len(l.bias))
	for k := range out {
		out[k] = l.bias[k] + dot(in.x, l.coef[k*len(in.x):])
	}
	return finish(l.link, out)
}

// vote picks the class by raw score, which still tells classes apart when their
// probabilities have both rounded to 1.
func (l *linear) vote(x []float64) int {
	if len(l.bias) == 1 {
		if l.bias[0]+dot(x, l.coef) > 0 {
			return 1
		}
		return 0
	}
	raw := linear{l.coef, l.bias, ""}
	return largest(raw.eval(input{x: x}))
}

func largest(values []float64) int {
	best := 0
	for i, v := range values {
		if v > values[best] {
			best = i
		}
	}
	return best
}

type trees struct {
	roots       []int32
	group       []int // which output each tree adds to, when a leaf holds one number
	feature     []int32
	threshold   []float64
	left, right []int32 // a split, or -1-leaf
	leaf        []float64
	width       int // numbers per leaf
	outputs     int
	bias        []float64
	mean        bool
	float32     bool // compare in 32 bits, as the library that trained it does
	strict      bool // equal to the threshold goes right
	link        string
}

func (t *trees) eval(in input) []float64 {
	x := in.x
	if t.float32 {
		x = make([]float64, len(in.x))
		for i, v := range in.x {
			x[i] = float64(float32(v))
		}
	}
	out := make([]float64, t.outputs)
	for i, at := range t.roots {
		for at >= 0 {
			v, threshold := x[t.feature[at]], t.threshold[at]
			if v < threshold || (v == threshold && !t.strict) {
				at = t.left[at]
			} else {
				at = t.right[at]
			}
		}
		leaf := int(-1 - at)
		if t.width == 1 {
			out[t.group[i]] += t.leaf[leaf]
			continue
		}
		for k := range out {
			out[k] += t.leaf[leaf*t.width+k]
		}
	}
	for k := range out {
		if t.mean {
			out[k] /= float64(len(t.roots))
		}
		if len(t.bias) == len(out) {
			out[k] += t.bias[k]
		}
	}
	return finish(t.link, out)
}

// evenTrees are CatBoost's: every split at the same depth of a tree is the same, so the
// answers to the splits are the leaf's number in binary.
type evenTrees struct {
	depth     []int
	feature   []int32
	threshold []float64
	leaf      []float64 // outputs in a row per leaf
	scale     float64
	bias      []float64
	link      string
}

func (t *evenTrees) eval(in input) []float64 {
	out := make([]float64, len(t.bias))
	split, leaf := 0, 0
	for _, depth := range t.depth {
		at := 0
		for d := 0; d < depth; d++ {
			if float32(in.x[t.feature[split]]) > float32(t.threshold[split]) {
				at |= 1 << d
			}
			split++
		}
		for k := range out {
			out[k] += t.leaf[leaf+at*len(out)+k]
		}
		leaf += len(out) << depth
	}
	for k := range out {
		out[k] = float64(out[k]*t.scale) + t.bias[k]
	}
	return finish(t.link, out)
}

type layer struct {
	inputs  int
	weights []float64 // one row per output
	bias    []float64
}

type network struct {
	layers []layer
	link   string
}

func (n *network) eval(in input) []float64 {
	x := in.x
	for i, l := range n.layers {
		out := make([]float64, len(l.bias))
		for k := range out {
			out[k] = l.bias[k] + dot(x, l.weights[k*l.inputs:])
			if i < len(n.layers)-1 && out[k] < 0 {
				out[k] = 0
			}
		}
		x = out
	}
	return finish(n.link, x)
}

type gaussian struct {
	mean, variance []float64 // one row per class
	bias           []float64
}

func (g *gaussian) eval(in input) []float64 {
	out := make([]float64, len(g.bias))
	for k := range out {
		total := 0.0
		for i, v := range in.x {
			d := v - g.mean[k*len(in.x)+i]
			total += float64(d*d) / g.variance[k*len(in.x)+i]
		}
		out[k] = g.bias[k] - float64(0.5*total)
	}
	return finish("softmax", out)
}

// svm is a support vector machine with an RBF kernel, as LIBSVM runs it: with classes, one
// model per pair of them.
type svm struct {
	gamma        float64
	vectors      []float64
	inputs       int
	coef         []float64
	bias         []float64
	counts       []int // vectors per class; nil when predicting an amount
	probA, probB []float64
}

func (s *svm) scores(x []float64) []float64 {
	n := len(s.vectors) / s.inputs
	kernel := make([]float64, n)
	for i := range kernel {
		total := 0.0
		for j, v := range s.vectors[i*s.inputs : (i+1)*s.inputs] {
			d := x[j] - v
			total += float64(d * d)
		}
		kernel[i] = math.Exp(-s.gamma * total)
	}
	if s.counts == nil {
		return []float64{dot(kernel, s.coef) + s.bias[0]}
	}
	starts := make([]int, len(s.counts)+1)
	for i, c := range s.counts {
		starts[i+1] = starts[i] + c
	}
	out := make([]float64, 0, len(s.bias))
	for i := range s.counts {
		for j := i + 1; j < len(s.counts); j++ {
			total := s.bias[len(out)]
			total += dot(kernel[starts[i]:starts[i+1]], s.coef[(j-1)*n+starts[i]:])
			total += dot(kernel[starts[j]:starts[j+1]], s.coef[i*n+starts[j]:])
			out = append(out, total)
		}
	}
	return out
}

func (s *svm) eval(in input) []float64 {
	scores := s.scores(in.x)
	if s.counts == nil {
		return scores
	}
	k := len(s.counts)
	pairs := make([][]float64, k)
	for i := range pairs {
		pairs[i] = make([]float64, k)
	}
	at := 0
	for i := 0; i < k; i++ {
		for j := i + 1; j < k; j++ {
			p := sigmoid(-(float64(scores[at]*s.probA[at]) + s.probB[at]))
			p = math.Min(math.Max(p, 1e-7), 1-1e-7)
			pairs[i][j], pairs[j][i] = p, 1-p
			at++
		}
	}
	return couple(pairs)
}

// vote is how a support vector machine picks a class: the one that wins most pairs, which
// isn't always the one with the highest probability.
func (s *svm) vote(x []float64) int {
	votes := make([]float64, len(s.counts))
	scores := s.scores(x)
	at := 0
	for i := range votes {
		for j := i + 1; j < len(votes); j++ {
			if scores[at] > 0 {
				votes[i]++
			} else {
				votes[j]++
			}
			at++
		}
	}
	return largest(votes)
}

// couple finds the class probabilities that fit the pairwise ones best. It follows
// multiclass_probability in LIBSVM, stopping rule included, to land on the same numbers.
func couple(r [][]float64) []float64 {
	k := len(r)
	q := make([][]float64, k)
	p, qp := make([]float64, k), make([]float64, k)
	for t := range q {
		p[t] = 1 / float64(k)
		q[t] = make([]float64, k)
	}
	for t := range q {
		for j := range q {
			if j != t {
				q[t][t] += float64(r[j][t] * r[j][t])
				q[t][j] = -r[j][t] * r[t][j]
			}
		}
	}
	for round := 0; round < max(100, k); round++ {
		pqp := 0.0
		for t := range q {
			qp[t] = dot(q[t], p)
			pqp += float64(p[t] * qp[t])
		}
		worst := 0.0
		for t := range q {
			worst = math.Max(worst, math.Abs(qp[t]-pqp))
		}
		if worst < 0.005/float64(k) {
			break
		}
		for t := range q {
			diff := (pqp - qp[t]) / q[t][t]
			p[t] += diff
			pqp = (pqp + diff*(diff*q[t][t]+2*qp[t])) / (1 + diff) / (1 + diff)
			for j := range q {
				qp[j] = (qp[j] + diff*q[t][j]) / (1 + diff)
				p[j] /= 1 + diff
			}
		}
	}
	return p
}
