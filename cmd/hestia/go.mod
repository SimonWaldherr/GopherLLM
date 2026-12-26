module github.com/SimonWaldherr/GopherLLM/cmd/hestia

go 1.27.3

replace github.com/SimonWaldherr/GopherLLM => ../..

require (
	github.com/SimonWaldherr/GopherLLM v1.7.0
	github.com/SimonWaldherr/tinySQL v0.74.0
	tinyRAG v0.0.0
)

require (
	github.com/Azure/go-ntlmssp v0.1.1 // indirect
	github.com/dustin/go-humanize v1.1.0 // indirect
	github.com/go-asn1-ber/asn1-ber v1.5.8 // indirect
	github.com/go-ldap/ldap/v3 v3.4.14 // indirect
	github.com/google/uuid v1.6.0 // indirect
	github.com/jonas-p/go-shp v0.1.1 // indirect
	github.com/kr/text v0.2.0 // indirect
	github.com/mattn/go-isatty v0.0.24 // indirect
	github.com/ncruces/go-strftime v1.1.0 // indirect
	github.com/remyoudompheng/bigfft v0.0.0-20230129092748-24d4a6f8daec // indirect
	github.com/robfig/cron/v3 v3.0.1 // indirect
	go.yaml.in/yaml/v3 v3.0.5 // indirect
	golang.org/x/crypto v0.59.0 // indirect
	golang.org/x/net v0.62.0 // indirect
	golang.org/x/sys v0.50.0 // indirect
	golang.org/x/text v0.44.0 // indirect
	gopkg.in/yaml.v3 v3.0.1 // indirect
	modernc.org/libc v1.81.0 // indirect
	modernc.org/mathutil v1.7.1 // indirect
	modernc.org/memory v1.12.1 // indirect
	modernc.org/sqlite v1.62.0 // indirect
	simonwaldherr.de/go/nanogo v1.10.0 // indirect
	simonwaldherr.de/go/smallr v0.0.5 // indirect
)

replace tinyRAG => ../../../tinyRAG
