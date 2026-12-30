package main

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"time"
	"unicode"
)

// prep turns one raw row into the numbers a model was trained on. It mirrors
// plainml/preprocessing.py step by step; anything changed there has to change here too.
type prep struct {
	Numeric         []string     `json:"numeric"`
	Dates           []dateColumn `json:"dates"`
	Categorical     []string     `json:"categorical"`
	MissingCategory string       `json:"missing_category"`
	Median          []float64    `json:"median"`
	Flagged         []int        `json:"flagged"` // numbers that get an "is missing" column
	Mean            []float64    `json:"mean"`
	Scale           []float64    `json:"scale"`
	Onehot          []onehot     `json:"onehot"`
	OnehotWidth     int          `json:"onehot_width"`
	Text            []textColumn `json:"text"`
}

type dateColumn struct {
	Name   string  `json:"name"`
	Format *string `json:"format"` // strftime style; nil means ISO dates only
}

type onehot struct {
	Values map[string]int `json:"values"`
	Other  int            `json:"other"` // the column for rare and unknown values, or -1
}

type textColumn struct {
	Name  string         `json:"name"`
	Words map[string]int `json:"words"`
	IDF   []float64      `json:"idf"`
}

var missing = math.NaN()

func (p *prep) transform(row map[string]any) ([]float64, error) {
	numbers := make([]float64, 0, len(p.Median))
	for _, name := range p.Numeric {
		v, err := toNumber(row[name])
		if err != nil {
			return nil, fmt.Errorf("column '%s': %w", name, err)
		}
		numbers = append(numbers, v)
	}
	for _, column := range p.Dates {
		parts, err := column.parts(row[column.Name])
		if err != nil {
			return nil, fmt.Errorf("column '%s': %w", column.Name, err)
		}
		numbers = append(numbers, parts[:]...)
	}

	width := len(numbers) + len(p.Flagged) + p.OnehotWidth
	for _, t := range p.Text {
		width += len(t.IDF)
	}
	x := make([]float64, 0, width)
	for i, v := range numbers {
		if math.IsNaN(v) {
			v = p.Median[i]
		}
		x = append(x, v)
	}
	for _, i := range p.Flagged {
		if math.IsNaN(numbers[i]) {
			x = append(x, 1)
		} else {
			x = append(x, 0)
		}
	}
	for i := range x {
		x[i] = float64(x[i]-p.Mean[i]) / p.Scale[i]
		if math.Abs(x[i]) > math.MaxFloat32 {
			return nil, fmt.Errorf("a number is too large")
		}
	}

	start := len(x)
	x = x[:start+p.OnehotWidth]
	for i, name := range p.Categorical {
		value, ok, err := toText(row[name])
		if err != nil {
			return nil, fmt.Errorf("column '%s': %w", name, err)
		}
		if !ok {
			value = p.MissingCategory
		} else {
			value = strings.TrimFunc(value, isSpace)
		}
		at, known := p.Onehot[i].Values[value]
		if !known {
			at = p.Onehot[i].Other
		}
		if at >= 0 {
			x[start+at] = 1
		}
	}
	for _, t := range p.Text {
		value, _, err := toText(row[t.Name])
		if err != nil {
			return nil, fmt.Errorf("column '%s': %w", t.Name, err)
		}
		x = append(x, t.weigh(value)...)
	}
	return x, nil
}

// --- numbers ---

const numberJunk = ",$€£¥₹%"

var plainNumber = regexp.MustCompile(`^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$`)

var errInfinite = fmt.Errorf("a number is infinite")

// toNumber understands "1,234", "$5", "45%" and "(12)" as well as plain numbers. Anything
// else is a blank, as in training.
func toNumber(value any) (float64, error) {
	switch v := value.(type) {
	case nil:
		return missing, nil
	case bool:
		if v {
			return 1, nil
		}
		return 0, nil
	case json.Number:
		return parseNumber(v.String())
	case string:
		text := strings.Map(func(r rune) rune {
			if isSpace(r) || strings.ContainsRune(numberJunk, r) {
				return -1
			}
			return r
		}, v)
		if len(text) >= 2 && text[0] == '(' && text[len(text)-1] == ')' {
			text = "-" + text[1:len(text)-1] // accounting negatives
		}
		switch strings.ToLower(strings.TrimLeft(text, "+-")) {
		case "inf", "infinity":
			return 0, errInfinite
		}
		if !plainNumber.MatchString(text) {
			return missing, nil
		}
		return parseNumber(text)
	}
	return 0, errNested
}

func parseNumber(text string) (float64, error) {
	v, err := strconv.ParseFloat(text, 64)
	if err != nil {
		return 0, errInfinite // out of range: the text is already known to be a number
	}
	return v, nil
}

// --- text and categories ---

var errNested = fmt.Errorf("send a single value, not a list or an object")

// toText writes a value the way Python does, so 1, 1.0 and "1" are the same category. The
// second result is false for a blank.
func toText(value any) (string, bool, error) {
	switch v := value.(type) {
	case nil:
		return "", false, nil
	case string:
		return v, true, nil
	case bool:
		if v {
			return "True", true, nil
		}
		return "False", true, nil
	case json.Number:
		text := v.String()
		if !strings.ContainsAny(text, ".eE") {
			if text == "-0" {
				text = "0"
			}
			return text, true, nil
		}
		f, err := parseNumber(text)
		if err != nil {
			return "", false, err
		}
		if f == math.Trunc(f) {
			text = strconv.FormatFloat(f, 'f', 0, 64)
			if text == "-0" {
				text = "0"
			}
			return text, true, nil
		}
		if math.Abs(f) < 1e-4 {
			return strconv.FormatFloat(f, 'e', -1, 64), true, nil
		}
		return strconv.FormatFloat(f, 'f', -1, 64), true, nil
	}
	return "", false, errNested
}

func isSpace(r rune) bool {
	return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f) // Python counts these four too
}

// weigh is TF-IDF: how often each known word appears, damped, weighted and scaled to length 1.
func (t *textColumn) weigh(value string) []float64 {
	out := make([]float64, len(t.IDF))
	// Python lowercases this one letter to an i and a separate dot, which ends a word
	value = strings.ReplaceAll(value, "İ", "i\u0307")
	words := strings.FieldsFunc(strings.ToLower(value), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r) && r != '_'
	})
	for _, word := range words {
		if at, ok := t.Words[word]; ok {
			out[at]++
		}
	}
	// in 32 bits at every step, like scikit-learn: a different last digit can fall on the
	// other side of a tree's split
	total := 0.0
	for i, count := range out {
		if count > 0 {
			weight := float32(float32(1+float32(math.Log(count))) * float32(t.IDF[i]))
			out[i] = float64(weight)
			total += float64(float32(weight * weight))
		}
	}
	if total > 0 {
		length := math.Sqrt(total)
		for i := range out {
			out[i] = float64(float32(out[i] / length))
		}
	}
	return out
}

// --- dates ---

// parts gives year, month, day, weekday (Monday is 0), hour and weekend; blanks if there's no date.
func (c *dateColumn) parts(value any) ([6]float64, error) {
	blank := [6]float64{missing, missing, missing, missing, missing, missing}
	if value == nil {
		return blank, nil
	}
	if _, isBool := value.(bool); isBool {
		return blank, fmt.Errorf("send dates as text")
	}
	text, _, err := toText(value)
	if err != nil {
		return blank, err
	}
	switch text {
	case "", "NaT", "nat", "NaN", "nan", "None", "NA", "N/A", "null", "<NA>":
		return blank, nil
	}
	var when time.Time
	var ok bool
	if c.Format != nil {
		if when, ok = parseDate(text, *c.Format); !ok {
			return blank, nil // as in training
		}
	} else if when, ok = parseISO(text); !ok {
		return blank, fmt.Errorf("send dates like 2026-01-31 or 2026-01-31T14:30:00, not '%s'", text)
	}
	day := (int(when.Weekday()) + 6) % 7
	weekend := 0.0
	if day >= 5 {
		weekend = 1
	}
	return [6]float64{
		float64(when.Year()), float64(when.Month()), float64(when.Day()),
		float64(day), float64(when.Hour()), weekend,
	}, nil
}

var isoFormats = []string{
	"%Y-%m-%d", "%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f",
	"%Y-%m-%d %H:%M%z", "%Y-%m-%d %H:%M:%S%z", "%Y-%m-%d %H:%M:%S.%f%z",
}

func parseISO(text string) (time.Time, bool) {
	if len(text) > 10 && text[10] == 'T' {
		text = text[:10] + " " + text[11:]
	}
	for _, format := range isoFormats {
		if when, ok := parseDate(text, format); ok {
			return when, true
		}
	}
	return time.Time{}, false
}

var months = []string{
	"january", "february", "march", "april", "may", "june", "july", "august", "september",
	"october", "november", "december",
}

var weekdays = []string{"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}

// parseDate reads text written in a strftime format (the directives plainml's guesser can
// return). Times with a zone become UTC.
func parseDate(text, format string) (time.Time, bool) {
	year, month, day, hour, minute, second, nano, offset := 1900, 1, 1, 0, 0, 0, 0, 0
	afternoon, twelve := false, false
	number := func(most int) (int, bool) {
		n := 0
		for n < len(text) && n < most && text[n] >= '0' && text[n] <= '9' {
			n++
		}
		if n == 0 {
			return 0, false
		}
		v, _ := strconv.Atoi(text[:n])
		text = text[n:]
		return v, true
	}
	name := func(names []string, short bool) (int, bool) {
		for i, full := range names {
			if short {
				full = full[:3]
			}
			if len(text) >= len(full) && strings.EqualFold(text[:len(full)], full) {
				text = text[len(full):]
				return i + 1, true
			}
		}
		return 0, false
	}
	for i := 0; i < len(format); i++ {
		if format[i] != '%' || i+1 == len(format) {
			if text == "" || text[0] != format[i] {
				return time.Time{}, false
			}
			text = text[1:]
			continue
		}
		i++
		ok := true
		switch format[i] {
		case 'Y':
			before := len(text)
			year, ok = number(4)
			ok = ok && before-len(text) == 4
		case 'y':
			year, ok = number(2)
			if year < 69 {
				year += 2000
			} else {
				year += 1900
			}
		case 'm':
			month, ok = number(2)
		case 'd':
			day, ok = number(2)
		case 'H':
			hour, ok = number(2)
		case 'I':
			hour, ok = number(2)
			twelve = true
			ok = ok && hour >= 1 && hour <= 12
		case 'M':
			minute, ok = number(2)
		case 'S':
			second, ok = number(2)
		case 'f':
			before := len(text)
			nano, ok = number(9)
			for digits := before - len(text); digits < 9; digits++ {
				nano *= 10
			}
		case 'b':
			month, ok = name(months, true)
		case 'B':
			month, ok = name(months, false)
		case 'a':
			_, ok = name(weekdays, true)
		case 'A':
			_, ok = name(weekdays, false)
		case 'p':
			var half int
			half, ok = name([]string{"am", "pm"}, false)
			afternoon = half == 2
		case 'z':
			offset, text, ok = parseOffset(text)
		default:
			ok = false
		}
		if !ok {
			return time.Time{}, false
		}
	}
	if twelve {
		hour %= 12
		if afternoon {
			hour += 12
		}
	}
	if text != "" || year < 1 || hour > 23 || minute > 59 || second > 59 {
		return time.Time{}, false
	}
	when := time.Date(year, time.Month(month), day, hour, minute, second, nano, time.UTC)
	if when.Day() != day || int(when.Month()) != month {
		return time.Time{}, false // 31 February
	}
	return when.Add(-time.Duration(offset) * time.Second), true
}

// parseOffset reads Z, +05:30, +0530 or +05, in seconds east of UTC.
func parseOffset(text string) (int, string, bool) {
	if text == "" {
		return 0, text, false
	}
	if text[0] == 'Z' {
		return 0, text[1:], true
	}
	if text[0] != '+' && text[0] != '-' {
		return 0, text, false
	}
	digits := strings.Replace(text[1:], ":", "", 1)
	if len(digits) != 2 && len(digits) != 4 {
		return 0, text, false
	}
	value, err := strconv.Atoi(digits)
	if err != nil {
		return 0, text, false
	}
	if len(digits) == 2 {
		value *= 100
	}
	seconds := value/100*3600 + value%100*60
	if text[0] == '-' {
		seconds = -seconds
	}
	return seconds, "", true
}
