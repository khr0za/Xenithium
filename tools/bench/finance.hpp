// Changed by khr0za.
// blueshift-bench: questions on financial reports (the income statement, balance sheet and cash flow statement of one
// invented company): ratios, margins, reconciling totals and a figure as JSON. They are graded as the quality questions
// are, and the items are this project's own text.
#pragma once

#include <span>

#include "quality.hpp"

namespace xenithium::bench {

std::span<const QualityItem> finance_items();

}  // namespace xenithium::bench
