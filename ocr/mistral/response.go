package mistral

import "encoding/json"

// Response contains the extracted pages and usage returned by Mistral OCR.
type Response struct {
	Model              string          `json:"model"`
	Pages              []Page          `json:"pages"`
	DocumentAnnotation json.RawMessage `json:"document_annotation,omitempty"`
	UsageInfo          UsageInfo       `json:"usage_info"`
}

// Page contains a zero-based page index, text and optional layout data.
type Page struct {
	Index            int             `json:"index"`
	Markdown         string          `json:"markdown"`
	Images           []Image         `json:"images"`
	Dimensions       *PageDimensions `json:"dimensions"`
	Tables           []Table         `json:"tables,omitempty"`
	Hyperlinks       []string        `json:"hyperlinks,omitempty"`
	Header           *string         `json:"header,omitempty"`
	Footer           *string         `json:"footer,omitempty"`
	Blocks           []Block         `json:"blocks,omitempty"`
	ConfidenceScores *PageConfidence `json:"confidence_scores,omitempty"`
}

// PageDimensions describes the raster image used for page coordinates.
type PageDimensions struct {
	DPI    int `json:"dpi"`
	Height int `json:"height"`
	Width  int `json:"width"`
}

// Block is a paragraph-level OCR region in reading order.
type Block struct {
	Type             string           `json:"type"`
	Content          string           `json:"content"`
	TopLeftX         int              `json:"top_left_x"`
	TopLeftY         int              `json:"top_left_y"`
	BottomRightX     int              `json:"bottom_right_x"`
	BottomRightY     int              `json:"bottom_right_y"`
	ImageID          *string          `json:"image_id,omitempty"`
	TableID          *string          `json:"table_id,omitempty"`
	ConfidenceScores *BlockConfidence `json:"confidence_scores,omitempty"`
}

// Image identifies an extracted page image and its optional payload.
type Image struct {
	ID              string  `json:"id"`
	TopLeftX        *int    `json:"top_left_x"`
	TopLeftY        *int    `json:"top_left_y"`
	BottomRightX    *int    `json:"bottom_right_x"`
	BottomRightY    *int    `json:"bottom_right_y"`
	ImageBase64     *string `json:"image_base64,omitempty"`
	ImageAnnotation *string `json:"image_annotation,omitempty"`
}

// Table contains a separately extracted Markdown or HTML table.
type Table struct {
	ID                   string           `json:"id"`
	Format               string           `json:"format"`
	Content              string           `json:"content"`
	WordConfidenceScores []WordConfidence `json:"word_confidence_scores,omitempty"`
}

// PageConfidence summarizes extraction confidence for a page.
type PageConfidence struct {
	AveragePageConfidenceScore float64          `json:"average_page_confidence_score"`
	MinimumPageConfidenceScore float64          `json:"minimum_page_confidence_score"`
	WordConfidenceScores       []WordConfidence `json:"word_confidence_scores,omitempty"`
}

// BlockConfidence contains the separate confidence signals for a block.
// The provider can omit a score when the signal is unavailable.
type BlockConfidence struct {
	AverageContentConfidenceScore *float64 `json:"average_content_confidence_score"`
	BlockTypeConfidenceScore      *float64 `json:"block_type_confidence_score"`
	MinimumContentConfidenceScore *float64 `json:"minimum_content_confidence_score"`
}

// WordConfidence is returned when word-level scoring is requested.
type WordConfidence struct {
	Text       string  `json:"text"`
	StartIndex int     `json:"start_index"`
	Confidence float64 `json:"confidence"`
}

// UsageInfo describes document size and pages processed by the service.
type UsageInfo struct {
	PagesProcessed int    `json:"pages_processed"`
	DocSizeBytes   *int64 `json:"doc_size_bytes"`
}
