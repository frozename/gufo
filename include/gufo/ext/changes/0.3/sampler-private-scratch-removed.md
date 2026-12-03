# Sampler private scratch removed

Sampling (`sampling.hpp`): the internal `LogitRowScratch` struct, documented
as not part of the API and never promised to extensions, is removed, as are
`SamplerState`'s private `candidate_scratch_` and `row_scratch_` members and
its private `AdjustedLogit`, `PrepareSelected`, `FilterSelected` and
`SelectedDistribution` member functions. `SamplerState`'s copy constructor
and copy assignment are now defaulted; they copy the same members. No
extension used the removed declarations. Source compatible; extensions that
embed `SamplerState` rebuild.
