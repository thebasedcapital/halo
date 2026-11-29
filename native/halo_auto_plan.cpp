#include "halo_auto_plan.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace halo::auto_plan {
namespace {

json optional_json(const std::optional<std::uint64_t>& value) {
    return value ? json(*value) : json(nullptr);
}

json optional_json(const std::optional<double>& value) {
    return value ? json(*value) : json(nullptr);
}

json metrics_json(const Metrics& metrics) {
    return {
        {"stored_bytes", optional_json(metrics.stored_bytes)},
        {"pack_seconds", optional_json(metrics.pack_seconds)},
        {"unpack_seconds", optional_json(metrics.unpack_seconds)},
        {"query_bytes", optional_json(metrics.query_bytes)},
    };
}

json candidate_json(const Candidate& candidate) {
    return {
        {"id", candidate.id},
        {"capabilities", candidate.capabilities},
        {"metrics", metrics_json(candidate.metrics)},
        {"settings", candidate.settings},
        {"evidence", candidate.evidence.empty() ? json(nullptr) : json(candidate.evidence)},
    };
}

template <typename T>
void check_limit(
    std::vector<std::string>& reasons,
    const char* name,
    const std::optional<T>& value,
    const std::optional<T>& limit
) {
    if (!limit) return;
    if (!value) reasons.push_back(std::string("unknown_") + name);
    else if (*value > *limit) reasons.push_back(std::string("exceeds_") + name);
}

bool metric_le(const std::optional<std::uint64_t>& left, const std::optional<std::uint64_t>& right) {
    if (!left || !right) return !left && !right;
    return *left <= *right;
}

bool metric_le(const std::optional<double>& left, const std::optional<double>& right) {
    if (!left || !right) return !left && !right;
    return *left <= *right;
}

bool metric_lt(const std::optional<std::uint64_t>& left, const std::optional<std::uint64_t>& right) {
    return left && right && *left < *right;
}

bool metric_lt(const std::optional<double>& left, const std::optional<double>& right) {
    return left && right && *left < *right;
}

// Unknown metrics are incomparable: they neither dominate nor are dominated on
// that axis. This prevents absence of evidence from looking like zero cost.
bool dominates(const Candidate& left, const Candidate& right) {
    if (!std::includes(
            left.capabilities.begin(), left.capabilities.end(),
            right.capabilities.begin(), right.capabilities.end())) {
        return false;
    }
    const auto& a = left.metrics;
    const auto& b = right.metrics;
    const bool no_worse = metric_le(a.stored_bytes, b.stored_bytes) &&
                          metric_le(a.pack_seconds, b.pack_seconds) &&
                          metric_le(a.unpack_seconds, b.unpack_seconds) &&
                          metric_le(a.query_bytes, b.query_bytes);
    const bool strictly_better = metric_lt(a.stored_bytes, b.stored_bytes) ||
                                 metric_lt(a.pack_seconds, b.pack_seconds) ||
                                 metric_lt(a.unpack_seconds, b.unpack_seconds) ||
                                 metric_lt(a.query_bytes, b.query_bytes);
    return no_worse && strictly_better;
}

double normalized(std::optional<std::uint64_t> value, std::uint64_t best) {
    if (!value) return std::numeric_limits<double>::infinity();
    return best == 0 ? (*value == 0 ? 1.0 : std::numeric_limits<double>::infinity())
                     : static_cast<double>(*value) / static_cast<double>(best);
}

double normalized(std::optional<double> value, double best) {
    if (!value) return std::numeric_limits<double>::infinity();
    return best == 0.0 ? (*value == 0.0 ? 1.0 : std::numeric_limits<double>::infinity()) : *value / best;
}

template <typename T, typename Getter>
T known_min(const std::vector<Candidate>& candidates, Getter getter, T fallback) {
    T result = fallback;
    for (const auto& candidate : candidates) {
        const auto value = getter(candidate.metrics);
        if (value) result = std::min(result, *value);
    }
    return result;
}

double score(const Candidate& candidate, const std::vector<Candidate>& frontier, Objective objective) {
    const auto best_size = known_min<std::uint64_t>(frontier, [](const Metrics& m) { return m.stored_bytes; }, UINT64_MAX);
    const auto best_pack = known_min<double>(frontier, [](const Metrics& m) { return m.pack_seconds; }, std::numeric_limits<double>::infinity());
    const auto best_unpack = known_min<double>(frontier, [](const Metrics& m) { return m.unpack_seconds; }, std::numeric_limits<double>::infinity());
    const auto size = normalized(candidate.metrics.stored_bytes, best_size);
    const auto pack = normalized(candidate.metrics.pack_seconds, best_pack);
    const auto unpack = normalized(candidate.metrics.unpack_seconds, best_unpack);
    if (objective == Objective::size) return size;
    if (objective == Objective::speed) return 0.5 * pack + 0.5 * unpack;
    return 0.5 * size + 0.25 * pack + 0.25 * unpack;
}

}  // namespace

std::string objective_name(Objective objective) {
    if (objective == Objective::size) return "size";
    if (objective == Objective::speed) return "speed";
    return "balanced";
}

Result select(const std::vector<Candidate>& candidates, const Constraints& constraints, Objective objective) {
    Result result;
    result.objective = objective;
    std::vector<Candidate> feasible;
    std::set<std::string> ids;
    for (const auto& candidate : candidates) {
        if (candidate.id.empty()) throw std::invalid_argument("planner candidate id must not be empty");
        if (!ids.insert(candidate.id).second) throw std::invalid_argument("duplicate planner candidate id: " + candidate.id);
        std::vector<std::string> reasons;
        for (const auto& capability : constraints.required_capabilities) {
            if (!candidate.capabilities.count(capability)) reasons.push_back("missing_capability:" + capability);
        }
        check_limit(reasons, "stored_bytes", candidate.metrics.stored_bytes, constraints.max_stored_bytes);
        check_limit(reasons, "pack_seconds", candidate.metrics.pack_seconds, constraints.max_pack_seconds);
        check_limit(reasons, "unpack_seconds", candidate.metrics.unpack_seconds, constraints.max_unpack_seconds);
        check_limit(reasons, "query_bytes", candidate.metrics.query_bytes, constraints.max_query_bytes);
        std::sort(reasons.begin(), reasons.end());
        if (reasons.empty()) feasible.push_back(candidate);
        else result.rejected.push_back({candidate.id, std::move(reasons)});
    }
    std::sort(feasible.begin(), feasible.end(), [](const Candidate& a, const Candidate& b) { return a.id < b.id; });
    std::sort(result.rejected.begin(), result.rejected.end(), [](const Rejection& a, const Rejection& b) {
        return a.candidate_id < b.candidate_id;
    });
    for (const auto& candidate : feasible) {
        const bool dominated = std::any_of(feasible.begin(), feasible.end(), [&](const Candidate& other) {
            return other.id != candidate.id && dominates(other, candidate);
        });
        if (!dominated) result.pareto_frontier.push_back(candidate);
    }
    if (!result.pareto_frontier.empty()) {
        const auto best = std::min_element(result.pareto_frontier.begin(), result.pareto_frontier.end(), [&](const Candidate& a, const Candidate& b) {
            const auto sa = score(a, result.pareto_frontier, objective);
            const auto sb = score(b, result.pareto_frontier, objective);
            if (std::isnan(sa) != std::isnan(sb)) return !std::isnan(sa);
            if (sa != sb) return sa < sb;
            return a.id < b.id;
        });
        result.selected = *best;
    }
    return result;
}

json Result::to_json() const {
    json frontier = json::array();
    for (const auto& candidate : pareto_frontier) frontier.push_back(candidate_json(candidate));
    json rejected_json = json::array();
    for (const auto& rejection : rejected) {
        rejected_json.push_back({{"id", rejection.candidate_id}, {"reasons", rejection.reasons}});
    }
    return {
        {"schema", "halo-auto-plan-v1"},
        {"objective", objective_name(objective)},
        {"selected", selected ? candidate_json(*selected) : json(nullptr)},
        {"pareto_frontier", std::move(frontier)},
        {"rejected", std::move(rejected_json)},
    };
}

}  // namespace halo::auto_plan
