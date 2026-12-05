package main

import (
	"bufio"
	"fmt"
	"os"
	"regexp"
	"strings"
)

type affixRule struct {
	strip string
	add   string
	cond  *regexp.Regexp
}

type affixGroup struct {
	crossProduct bool
	rules        []affixRule
}

type hunspellAffix struct {
	noSuggestFlag rune
	prefixes      map[rune]affixGroup
	suffixes      map[rune]affixGroup
}

func loadHunspellAffix(path string) (*hunspellAffix, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	aff := &hunspellAffix{
		noSuggestFlag: '!',
		prefixes:      make(map[rune]affixGroup),
		suffixes:      make(map[rune]affixGroup),
	}

	scanner := bufio.NewScanner(f)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		switch fields[0] {
		case "NOSUGGEST":
			runes := []rune(fields[1])
			if len(runes) > 0 {
				aff.noSuggestFlag = runes[0]
			}
		case "PFX", "SFX":
			if len(fields) < 4 {
				continue
			}
			flagRunes := []rune(fields[1])
			if len(flagRunes) != 1 {
				continue
			}
			flagCh := flagRunes[0]
			isPrefix := fields[0] == "PFX"
			target := aff.suffixes
			if isPrefix {
				target = aff.prefixes
			}

			// Header line: PFX/SFX <flag> <Y|N> <count>
			if len(fields) == 4 && (fields[2] == "Y" || fields[2] == "N") {
				grp := target[flagCh]
				grp.crossProduct = fields[2] == "Y"
				target[flagCh] = grp
				continue
			}

			// Rule line: PFX/SFX <flag> <strip> <add> <condition>
			if len(fields) < 5 {
				continue
			}
			strip := fields[2]
			if strip == "0" {
				strip = ""
			}
			add := fields[3]
			if add == "0" {
				add = ""
			}
			// Drop any continuation flags after '/'
			if idx := strings.IndexByte(add, '/'); idx >= 0 {
				add = add[:idx]
			}
			condStr := fields[4]
			var condRe *regexp.Regexp
			if condStr != "." {
				pattern := condStr + "$"
				if isPrefix {
					pattern = "^" + condStr
				}
				re, err := regexp.Compile(pattern)
				if err != nil {
					return nil, fmt.Errorf("compile affix condition %q: %w", condStr, err)
				}
				condRe = re
			}
			grp := target[flagCh]
			grp.rules = append(grp.rules, affixRule{
				strip: strip,
				add:   add,
				cond:  condRe,
			})
			target[flagCh] = grp
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return aff, nil
}

func (a *hunspellAffix) expandStem(stem string, flags string) []string {
	out := make([]string, 0, 16)
	out = append(out, stem)

	var pfxCross []string
	for _, fl := range flags {
		grp, ok := a.prefixes[fl]
		if !ok {
			continue
		}
		for _, r := range grp.rules {
			if r.cond != nil && !r.cond.MatchString(stem) {
				continue
			}
			if r.strip != "" && !strings.HasPrefix(stem, r.strip) {
				continue
			}
			derived := r.add + stem[len(r.strip):]
			out = append(out, derived)
			if grp.crossProduct {
				pfxCross = append(pfxCross, derived)
			}
		}
	}

	applySuffix := func(base string, grp affixGroup) {
		for _, r := range grp.rules {
			if r.cond != nil && !r.cond.MatchString(base) {
				continue
			}
			if r.strip != "" && !strings.HasSuffix(base, r.strip) {
				continue
			}
			derived := base[:len(base)-len(r.strip)] + r.add
			out = append(out, derived)
		}
	}

	for _, fl := range flags {
		grp, ok := a.suffixes[fl]
		if !ok {
			continue
		}
		applySuffix(stem, grp)
		if grp.crossProduct {
			for _, pb := range pfxCross {
				applySuffix(pb, grp)
			}
		}
	}

	return out
}

// loadNoSuggestSet parses a Hunspell .dic (and optional .aff) file and returns
// the lowercased set of all stems flagged with NOSUGGEST and their inflected forms.
func loadNoSuggestSet(dicPath, affPath string) (map[string]struct{}, int, error) {
	if dicPath == "" {
		return map[string]struct{}{}, 0, nil
	}

	var aff *hunspellAffix
	var err error
	if affPath != "" {
		aff, err = loadHunspellAffix(affPath)
		if err != nil {
			return nil, 0, fmt.Errorf("load aff %s: %w", affPath, err)
		}
	} else {
		aff = &hunspellAffix{noSuggestFlag: '!'}
	}

	f, err := os.Open(dicPath)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()

	blocked := make(map[string]struct{}, 256)
	flaggedStems := 0

	scanner := bufio.NewScanner(f)
	// First line of Hunspell .dic is entry count.
	first := true
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if first {
			first = false
			if _, parseErr := fmt.Sscanf(line, "%d", new(int)); parseErr == nil && !strings.Contains(line, "/") {
				continue
			}
		}
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		// Strip optional morphological fields separated by tab/space.
		if sp := strings.IndexAny(line, " \t"); sp >= 0 {
			line = line[:sp]
		}
		slash := strings.IndexByte(line, '/')
		if slash < 0 {
			continue
		}
		stem := line[:slash]
		flags := line[slash+1:]
		if !strings.ContainsRune(flags, aff.noSuggestFlag) {
			continue
		}
		flaggedStems++
		expanded := aff.expandStem(stem, flags)
		for _, w := range expanded {
			blocked[strings.ToLower(w)] = struct{}{}
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, 0, err
	}
	return blocked, flaggedStems, nil
}
