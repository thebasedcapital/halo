// Prior bytes generated from halo_cm3_prior.bin; provenance: docs/cm3-prior/.
#include "halo_cm3_prior.hpp"
namespace halo::cm3 {
const std::uint8_t kStaticPrior[1048576] = {
#include "halo_cm3_prior.inc"
};
static_assert(sizeof(kStaticPrior) == 1048576);
} // namespace halo::cm3
