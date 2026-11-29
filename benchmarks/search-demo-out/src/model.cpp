#include <stdexcept>

void model_hash_mismatch() {
    throw std::runtime_error("refuse decode when the model hash mismatch is detected");
}
