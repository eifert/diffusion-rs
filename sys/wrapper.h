#include <include/stable-diffusion.h>
#include <ggml/include/ggml-backend.h>
// Internal enum definitions plus their name/parse helpers. These are not part
// of the public C API, but they are compiled into the static library and are
// the canonical source for enum discriminants and wire strings.
#include <src/core/option_types.h>
