package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"slices"
	"strings"
)

type completionAssertion struct {
	QueryID   string   `json:"query_id,omitempty"`
	Benchmark string   `json:"benchmark"`
	Expected  []string `json:"expected"`
	Command   string   `json:"command"`
	Rank      int      `json:"rank0"`
	Platform  string   `json:"upstream_platform"`
}

type externalCount struct {
	N               int `json:"n"`
	Top1            int `json:"top1"`
	Top3            int `json:"top3"`
	EditDistance    int `json:"edit_distance"`
	ReferenceLength int `json:"reference_length"`
	Passed          int `json:"passed"`
}

func (r *externalCount) observe(a completionAssertion, candidates []string) {
	r.N++
	pos := slices.IndexFunc(candidates, func(s string) bool { return slices.Contains(a.Expected, s) })
	if pos == 0 {
		r.Top1++
	}
	if pos >= 0 && pos < 3 {
		r.Top3++
	}
	if a.Benchmark == "mozc" {
		hit := pos >= 0 && pos <= a.Rank
		if hit != strings.Contains(a.Command, "Not Expected") {
			r.Passed++
		}
		return
	}
	hyp := ""
	if len(candidates) > 0 {
		hyp = candidates[0]
	}
	_, dist, n := calcMinCERDetail(a.Expected, hyp)
	r.EditDistance += dist
	r.ReferenceLength += n
}

func cmdScoreCompletions(args []string) {
	fs := flag.NewFlagSet("score-completions", flag.ExitOnError)
	assertions := fs.String("assertions", "", "external benchmark assertions")
	ranked := fs.String("ranked", "", "ranked observed queries (id and candidates)")
	check(fs.Parse(args))
	data, err := os.ReadFile(*assertions)
	check(err)
	var refs map[string]completionAssertion
	check(json.Unmarshal(data, &refs))
	byQuery := make(map[string][]completionAssertion)
	for id, assertion := range refs {
		query := assertion.QueryID
		if query == "" {
			query = id
		}
		byQuery[query] = append(byQuery[query], assertion)
	}
	source, err := os.Open(*ranked)
	check(err)
	defer source.Close()
	sc := bufio.NewScanner(source)
	sc.Buffer(make([]byte, 65536), 1<<22)
	report := map[string]*externalCount{}
	for sc.Scan() {
		var row struct {
			ID         string
			Candidates []string
		}
		check(json.Unmarshal(sc.Bytes(), &row))
		conditions, ok := byQuery[row.ID]
		if !ok {
			panic("unknown or duplicate query: " + row.ID)
		}
		delete(byQuery, row.ID)
		for _, a := range conditions {
			label := a.Benchmark
			if label == "mozc" {
				label += "/" + a.Platform + "/" + a.Command
			}
			if report[label] == nil {
				report[label] = &externalCount{}
			}
			report[label].observe(a, row.Candidates)
		}
	}
	check(sc.Err())
	if len(byQuery) != 0 {
		panic(fmt.Sprintf("%d missing external queries", len(byQuery)))
	}
	check(json.NewEncoder(os.Stdout).Encode(report))
}
