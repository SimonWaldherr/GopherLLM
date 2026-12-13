package mlximport

// Expose the config schema to the end-to-end loader fixtures.
type TestBonsaiConfig = bonsaiConfig
type TestBonsaiTextConfig = hybridTextConfig
type TestBonsaiManifest = bonsaiManifest
type TestBonsaiModule = bonsaiModule
type TestModelConfig = modelConfig

func (t *hybridTextConfig) SetBase(c modelConfig) { t.modelConfig = c }
