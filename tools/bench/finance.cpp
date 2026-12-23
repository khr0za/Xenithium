// Changed by khr0za.
// blueshift-bench: questions on financial reports, each with one checkable answer, graded as the quality questions are
// (quality.hpp). The three statements are one invented company, Veldra Industries; its figures add up, and every answer
// is exact or rounded as its question says.
#include "finance.hpp"

#include <array>

namespace xenithium::bench {
namespace {

constexpr std::string_view kIncomeStatement =
    "Veldra Industries, income statement for the year. All figures are in thousands of US dollars, this year first and the "
    "prior year in brackets. Revenue 48,000 (40,000). Cost of revenue 29,000 (25,000). Gross profit 19,000 (15,000). Operating "
    "expenses 9,000 (8,000). Operating income 10,000 (7,000). Interest expense 1,000 (1,500). Income tax 2,000 (1,200). Net "
    "income 7,000 (4,300).";

constexpr std::string_view kBalanceSheet =
    "Veldra Industries, balance sheet at the end of the year, in thousands of US dollars. Cash 6,000. Accounts receivable 4,000. "
    "Inventory 5,000. Total current assets 15,000. Property, plant and equipment 22,000. Total assets 37,000. Accounts payable "
    "3,500. Short-term debt 2,500. Total current liabilities 6,000. Long-term debt 10,000. Total liabilities 16,000. "
    "Shareholders' equity 21,000.";

constexpr std::string_view kCashFlow =
    "Veldra Industries, cash flow statement for the year, in thousands of US dollars. Cash from operating activities 9,000. "
    "Capital expenditure (3,500). Cash used in investing activities (3,500). Dividends paid (2,000). Debt repaid (1,000). Cash "
    "used in financing activities (3,000). Cash at the start of the year 3,500. Net change in cash 2,500. Cash at the end of the "
    "year 6,000.";

constexpr std::array kItems = {
    // the income statement: growth, margins, a reconciliation from operating income
    QualityItem{"fin-revenue-growth", "income-statement", kIncomeStatement,
                "By what percentage did revenue grow this year compared with the prior year? Round to the nearest whole percent.", AnswerKind::number, "20"},
    QualityItem{"fin-gross-margin", "income-statement", kIncomeStatement,
                "What is this year's gross margin, gross profit as a percentage of revenue? Round to the nearest whole percent.", AnswerKind::number, "40"},
    QualityItem{"fin-prior-net-margin", "income-statement", kIncomeStatement,
                "What was the prior year's net margin, net income as a percentage of revenue? Round to the nearest whole percent.", AnswerKind::number, "11"},
    QualityItem{"fin-operating-gain", "income-statement", kIncomeStatement, "By how many thousand dollars did operating income grow this year?", AnswerKind::number,
                "3000"},
    QualityItem{"fin-net-reconcile", "income-statement", kIncomeStatement,
                "Start from operating income and subtract interest expense and income tax. What is the result, in thousand dollars?", AnswerKind::number, "7000"},
    QualityItem{"fin-effective-tax", "income-statement", kIncomeStatement,
                "What is this year's effective tax rate: income tax as a percentage of income before tax, where income before tax is operating income less interest "
                "expense? Round to the nearest whole percent.",
                AnswerKind::number, "22"},
    QualityItem{"fin-opex-ratio", "income-statement", kIncomeStatement,
                "What were this year's operating expenses as a percentage of revenue? Round to the nearest whole percent.", AnswerKind::number, "19"},
    // the same statement as a structured reply
    QualityItem{"fin-json-net-income", "json-extract", kIncomeStatement,
                "Return this year's net income as a JSON object with the key net_income and the value in thousand dollars, written without thousands separators.",
                AnswerKind::words, "net_income 7000"},

    // the balance sheet: liquidity, leverage, the structure of the assets
    QualityItem{"fin-current-ratio", "balance-sheet", kBalanceSheet,
                "What is the current ratio, current assets divided by current liabilities? Give one decimal place.", AnswerKind::number, "2.5"},
    QualityItem{"fin-quick-ratio", "balance-sheet", kBalanceSheet,
                "What is the quick ratio, cash plus accounts receivable divided by current liabilities? Give two decimal places.", AnswerKind::number, "1.67"},
    QualityItem{"fin-debt-equity", "balance-sheet", kBalanceSheet,
                "What is the ratio of total liabilities to shareholders' equity? Give two decimal places.", AnswerKind::number, "0.76"},
    QualityItem{"fin-ppe-share", "balance-sheet", kBalanceSheet,
                "What share of total assets is property, plant and equipment? Round to the nearest whole percent.", AnswerKind::number, "59"},
    QualityItem{"fin-equity", "balance-sheet", kBalanceSheet, "What is shareholders' equity, in thousand dollars?", AnswerKind::number, "21000"},

    // the cash flow statement: free cash flow, the change in cash, the cash carried forward
    QualityItem{"fin-free-cash", "cash-flow", kCashFlow,
                "What is free cash flow, cash from operating activities minus capital expenditure, in thousand dollars?", AnswerKind::number, "5500"},
    QualityItem{"fin-net-change", "cash-flow", kCashFlow, "What is the net change in cash for the year, in thousand dollars?", AnswerKind::number, "2500"},
    QualityItem{"fin-ending-cash", "cash-flow", kCashFlow,
                "Add the net change in cash to the cash at the start of the year. What is the result, in thousand dollars?", AnswerKind::number, "6000"},
    QualityItem{"fin-payout", "cash-flow", kCashFlow, "Dividends paid as a percentage of free cash flow. Round to the nearest whole percent.", AnswerKind::number,
                "36"},
};

}  // namespace

std::span<const QualityItem> finance_items() { return kItems; }

}  // namespace xenithium::bench
