#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "halo_json.hpp"

namespace halo::auto_plan {

using json = halo::json;

enum class Objective {
    size,
    speed,
    balanced,
};

struct Metrics {
    std::optional<std::uint64_t> stored_bytes;
    std::optional<double> pack_seconds;
    std::optional<double> unpack_seconds;
    std::optional<std::uint64_t> query_bytes;
};

struct Candidate {
    std::string id;
    std::set<std::string> capabilities;
    Metrics metrics;
    json settings = json::object();
    std::string evidence;
};

struct Constraints {
    std::set<std::string> required_capabilities;
    std::optional<std::uint64_t> max_stored_bytes;
    std::optional<double> max_pack_seconds;
    std::optional<double> max_unpack_seconds;
    std::optional<std::uint64_t> max_query_bytes;
};

struct Rejection {
    std::string candidate_id;
    std::vector<std::string> reasons;
};

struct Result {
    std::optional<Candidate> selected;
    std::vector<Candidate> pareto_frontier;
    std::vector<Rejection> rejected;
    Objective objective = Objective::balanced;

    json to_json() const;
};

// Selects from evidence-backed candidates. A missing metric is allowed unless
// that metric has a hard constraint. Selection and JSON output are independent
// of the input candidate order.
Result select(
    const std::vector<Candidate>& candidates,
    const Constraints& constraints,
    Objective objective = Objective::balanced
);

std::string objective_name(Objective objective);

}  // namespace halo::auto_plan
