// Package mediawiki implements shared request and response types for MediaWiki.
package mediawiki

import (
	"context"
	"net/http"
	"net/url"
	"strconv"
)

// Page is one result from MediaWiki's REST page search.
type Page struct {
	Key         string `json:"key"`
	Title       string `json:"title"`
	Excerpt     string `json:"excerpt"`
	Description string `json:"description"`
}

// SearchPages builds a REST page search. The caller's read function owns
// HTTP transport, response limits and error reporting.
func SearchPages(ctx context.Context, base, query string, limit int, read func(*http.Request, any) error) ([]Page, error) {
	params := url.Values{"q": {query}, "limit": {strconv.Itoa(limit)}}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, base+"/w/rest.php/v1/search/page?"+params.Encode(), nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	var response struct {
		Pages []Page `json:"pages"`
	}
	if err := read(req, &response); err != nil {
		return nil, err
	}
	return response.Pages, nil
}
