#include "halo_auto_plan.hpp"

#include <algorithm>
#include <cassert>
#include <iostream>

using halo::auto_plan::Candidate;
using halo::auto_plan::Constraints;
using halo::auto_plan::Metrics;
using halo::auto_plan::Objective;

Candidate candidate(std::string id, std::uint64_t bytes, double pack, double unpack) {
    return {std::move(id), {"exact"}, Metrics{bytes, pack, unpack, std::nullopt}, {}, "unit"};
}

int main() {
    {
        auto missing = candidate("missing-query", 50, 1, 1);
        missing.capabilities.insert("query");
        Constraints constraints;
        constraints.required_capabilities = {"exact", "query"};
        constraints.max_query_bytes = 100;
        const auto result = halo::auto_plan::select({missing}, constraints);
        assert(!result.selected);
        assert(result.rejected.at(0).reasons.at(0) == "unknown_query_bytes");
    }
    {
        Constraints constraints;
        constraints.max_stored_bytes = 100;
        constraints.max_pack_seconds = 5;
        const auto result = halo::auto_plan::select({candidate("large", 101, 1, 1), candidate("slow", 90, 6, 1)}, constraints);
        assert(!result.selected);
        assert(result.rejected.size() == 2);
    }
    {
        const auto dominated = candidate("dominated", 120, 3, 3);
        const auto small = candidate("small", 80, 8, 8);
        const auto fast = candidate("fast", 100, 1, 1);
        const auto result = halo::auto_plan::select({dominated, small, fast}, {}, Objective::size);
        assert(result.pareto_frontier.size() == 2);
        assert(result.selected->id == "small");
    }
    {
        auto unknown = candidate("unknown-size", 1, 1, 1);
        unknown.metrics.stored_bytes.reset();
        const auto known = candidate("known", 100, 2, 2);
        const auto result = halo::auto_plan::select({unknown, known}, {}, Objective::size);
        assert(result.pareto_frontier.size() == 2);  // missing evidence cannot dominate known evidence
        assert(result.selected->id == "known");
    }
    {
        auto queryable = candidate("queryable", 100, 2, 2);
        queryable.capabilities.insert("query");
        const auto smaller_but_not_queryable = candidate("plain", 90, 1, 1);
        const auto result = halo::auto_plan::select({queryable, smaller_but_not_queryable}, {}, Objective::balanced);
        assert(result.pareto_frontier.size() == 2);  // a cheaper plan cannot dominate capabilities it lacks
    }
    {
        std::vector<Candidate> forward{candidate("zeta", 100, 1, 1), candidate("alpha", 100, 1, 1)};
        auto reverse = forward;
        std::reverse(reverse.begin(), reverse.end());
        const auto a = halo::auto_plan::select(forward, {}, Objective::balanced).to_json();
        const auto b = halo::auto_plan::select(reverse, {}, Objective::balanced).to_json();
        assert(a == b);
        assert(a["selected"]["id"] == "alpha");
    }
    std::cout << "halo_auto_plan_test: ok\n";
}
