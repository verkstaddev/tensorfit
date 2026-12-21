package tensorfit

import (
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// ParseGPUAllocations parses a CLI setup string such as
// "rtx-4090,rtx-4090,rtx-3090:2". Each entry is "id" or "id:count".
func ParseGPUAllocations(spec string) ([]GPUAllocation, error) {
	if strings.TrimSpace(spec) == "" {
		return nil, errors.New("GPU list is empty")
	}
	parts := strings.Split(spec, ",")
	out := make([]GPUAllocation, 0, len(parts))
	for i, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			return nil, fmt.Errorf("GPU entry %d is empty", i+1)
		}
		id := part
		count := 1
		if before, after, ok := strings.Cut(part, ":"); ok {
			id = strings.TrimSpace(before)
			after = strings.TrimSpace(after)
			if id == "" {
				return nil, fmt.Errorf("GPU entry %d has no id", i+1)
			}
			for _, r := range after {
				if r < '0' || r > '9' {
					return nil, fmt.Errorf("GPU entry %d (%q): count must be a positive integer", i+1, part)
				}
			}
			n, err := strconv.Atoi(after)
			if err != nil || n < 1 {
				return nil, fmt.Errorf("GPU entry %d (%q): count must be a positive integer", i+1, part)
			}
			count = n
		}
		out = append(out, GPUAllocation{ID: id, Count: count})
	}
	return out, nil
}

// ParseIDList parses a comma-separated list of ids. An empty string returns
// nil. Empty entries are rejected.
func ParseIDList(spec string) ([]string, error) {
	if strings.TrimSpace(spec) == "" {
		return nil, nil
	}
	parts := strings.Split(spec, ",")
	out := make([]string, 0, len(parts))
	for i, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			return nil, fmt.Errorf("entry %d is empty", i+1)
		}
		out = append(out, part)
	}
	return out, nil
}
