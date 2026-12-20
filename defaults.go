package tensorfit

import _ "embed"

// The default catalogs are embedded so the binary works without extra files.
// A user can replace any of them with a file flag on the CLI.
var (
	//go:embed catalogs/models.json
	embeddedModels []byte
	//go:embed catalogs/gpus.json
	embeddedGPUs []byte
	//go:embed catalogs/quants.json
	embeddedQuants []byte
)

// DefaultCatalog returns a fresh copy of the built-in catalog.
// It panics only if the embedded data is invalid, which the test suite checks.
func DefaultCatalog() *Catalog {
	c, err := LoadCatalog(embeddedModels, embeddedGPUs, embeddedQuants)
	if err != nil {
		panic("tensorfit: invalid embedded catalog: " + err.Error())
	}
	return c
}
